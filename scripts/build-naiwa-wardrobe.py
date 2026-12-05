"""Compile pose-registered wardrobe sprites from the selected native frames.

The native body is preserved. A shared, contact-registered anatomical material
field is transported bidirectionally through each source sequence. Source
occlusion and luminance supply depth cues and lighting.
Only referenced frame indices are packed. A role atlas is a derived delivery
artifact, not a second animation library.
"""
import cv2
import numpy as np
import base64
import io
import json
import math
import sys
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image, ImageDraw, ImageChops, ImageStat

ROOT = Path(sys.argv[1])
manifest = json.loads((ROOT / 'assets/naiwa/manifest.json').read_text(encoding='utf-8'))
demand = json.load(sys.stdin)
clips = manifest['clips']
unit = manifest['unit']
# The original global swept envelope remains the collision authority.
left = min(c['x'] for c in clips.values())
top = min(c['y'] for c in clips.values())
right = max(c['x'] + c['w'] for c in clips.values())
bottom = max(c['y'] + c['h'] for c in clips.values())
pad = math.ceil(unit / 10)
sources = {}

def smooth(a,b,x):
    t=np.clip((x-a)/(b-a),0.,1.)
    return t*t*(3-2*t)

def band(t,lo,hi,edge):
    return smooth(lo-edge,lo+edge,t)*(1-smooth(hi-edge,hi+edge,t))

def mix(a,b,t):
    a,b=np.asarray(a,dtype=np.float32),np.asarray(b,dtype=np.float32)
    return a+(b-a)*np.asarray(t)[...,None]

def native_frame(c,i):
    if c['file'] not in sources:
        sources[c['file']]=Image.open(ROOT/'assets/naiwa'/c['file']).convert('RGBA')
    x=i%c['columns']*c['w'];y=i//c['columns']*c['h']
    return sources[c['file']].crop((x,y,x+c['w'],y+c['h']))

def canvas(c,i):
    x=max(left,c['x']-pad);y=max(top,c['y']-pad)
    X=min(right,c['x']+c['w']+pad);Y=min(bottom,c['y']+c['h']+pad)
    frame=Image.new('RGBA',(X-x,Y-y))
    frame.paste(native_frame(c,i),(c['x']-x,c['y']-y))
    return frame,x,y

def center(x,y,w):
    n=max(float(w.sum()),np.finfo(np.float32).eps)
    return np.array([(x*w).sum()/n,(y*w).sum()/n],np.float32)

def geometry(im,x,y):
    rgba=np.asarray(im,dtype=np.float32)/255
    lum=rgba[...,:3]@np.array([.3,.6,.1],np.float32)
    alpha=rgba[...,3];mask=alpha>.2
    dist=cv2.distanceTransform(mask.astype(np.uint8),cv2.DIST_L2,5)
    core=dist**4;torso=center(x,y,core)
    cx,cy=torso;r=max(float(dist.max()),1.)
    ys,xs=np.nonzero(mask)
    aspect=float(smooth(.85,1.55,(xs.max()-xs.min()+1)/(ys.max()-ys.min()+1)))
    dx,dy=x-cx,y-cy;rho=np.hypot(dx,dy)/r
    blur=lambda v:cv2.GaussianBlur(v,(0,0),max(1.,r/5))
    local=blur(lum*alpha)/np.maximum(blur(alpha),.01)
    eyes=np.maximum(local-lum,0)*smooth(.48,.16,lum)*smooth(.6,1.1,rho)*smooth(2.5,1.8,rho)*smooth(cy+r*.5,cy-r*.35,y)*(alpha>.8)*(dist>.7)
    # Sample overlapping potential head lobes. Thick silhouette support,
    # radial separation, and compact eye contrast distinguish head from limbs.
    candidates=[];scores=[];evidence=[]
    n=max(7,math.ceil(math.pi*r/(r/3)))
    for angle in np.linspace(-math.pi*1.08,math.pi*.08,n):
        d=np.array([math.cos(angle),math.sin(angle)],np.float32)
        target=torso+d*r*(1.15+.35*aspect*abs(d[0]))
        region=np.exp(-((x-target[0])**2+(y-target[1])**2)/max(1.,(.48*r)**2))*alpha*smooth(.45,.85,rho)*smooth(0,.3,dist/r)
        h=center(x,y,region)
        localeyes=eyes*np.exp(-((x-h[0])**2+(y-h[1])**2)/max(1.,(.65*r)**2))
        strength=float(localeyes.sum())
        if strength>1e-7:
            e=center(x,y,localeyes);v=torso-e
            e+=v/max(float(np.linalg.norm(v)),1.)*r*.13
            w=strength/(strength+.2)
            h=h*(1-w)+e*w
        v=(h-torso)/r
        separation=float(np.linalg.norm(v))
        thick=float(sample(dist,h))/r
        shape=max(1e-4,(separation-.45)*max(thick,0.))
        orientation=(1-aspect)*(-v[1])+aspect*abs(v[0])
        scores.append(math.log(shape+.03)+orientation+2*math.log1p(strength*5))
        candidates.append(h);evidence.append(strength)
    gray=np.rint(np.clip((.75*lum+.25)*alpha,0,1)*255).astype(np.uint8)
    return {'gray':gray,'alpha':alpha,'mask':mask,'dist':dist,'core':core,'torso':torso,'r':r,
        'candidates':np.asarray(candidates,np.float32),'scores':np.asarray(scores),'evidence':evidence}

def anatomy(g,head,eye_strength,x,y):
    torso=g['torso'];r=g['r'];core=g['core'];dist=g['dist']
    dx,dy=x-torso[0],y-torso[1]
    axis=torso-head
    axis/=max(float(np.linalg.norm(axis)),1.)
    cross=np.array([axis[1],-axis[0]],np.float32)
    longitudinal=dx*axis[0]+dy*axis[1]
    transverse=dx*cross[0]+dy*cross[1]
    mass=max(float(core.sum()),1.)
    width=max(r*.78,2.2*math.sqrt(float((core*transverse**2).sum()/mass)))
    length=max(r*.78,2.2*math.sqrt(float((core*longitudinal**2).sum()/mass)))
    hr=max(1.,min(r*.57,float(sample(dist,head))))
    hdist=float(np.dot(torso-head,axis))
    extent=max(hdist+hr+length,1.)
    u=transverse/width
    v=(longitudinal+hdist+hr)/extent
    body=smooth(1.48,.98,np.hypot(transverse/width,longitudinal/length))
    body*=smooth(.65,1.32,np.hypot(x-head[0],y-head[1])/hr)
    field=np.stack((u,v,body),axis=-1).astype(np.float32)
    front=(1-float(smooth(.25,.85,abs(axis[0]))))*float(smooth(.012,.16,eye_strength))
    return {'field':field,'gray':g['gray'],'alpha':g['alpha'],'head':head,'torso':torso,'radius':hr,'front':front}

def head_path(geometries,pairs):
    # Global sequence-level tracking. Candidate emissions are constrained by
    # bidirectional optical flow, so a briefly occluded eye cannot send a hat
    # from the head to the back or feet.
    score=geometries[0]['scores'].copy();parents=[]
    for k,(forward,backward) in enumerate(pairs,1):
        a,b=geometries[k-1],geometries[k]
        p,q=a['candidates'],b['candidates']
        pred=p+np.stack([sample(forward,v) for v in p])
        rev=q+np.stack([sample(backward,v) for v in q])
        sigma=max(1.,min(a['r'],b['r'])/4)
        err=((pred[:,None,:]-q[None,:,:])**2).sum(axis=2)+((p[:,None,:]-rev[None,:,:])**2).sum(axis=2)
        transition=score[:,None]-err/(2*sigma*sigma)
        parent=transition.argmax(axis=0);parents.append(parent)
        score=transition[parent,np.arange(len(q))]+b['scores']
        score-=score.max()
    path=[int(score.argmax())]
    for parent in reversed(parents):path.append(int(parent[path[-1]]))
    return path[::-1]

def crown(g,head,r):
    # A frog crawling on its belly still has an upward crown: the torso
    # longitudinal axis is not a headwear rotation. Attach to the local
    # upper silhouette near the tracked head, with the contour tangent.
    mask=g['mask'];H,W=mask.shape
    x=float(np.clip(head[0],0,W-1));y=float(np.clip(head[1],0,H-1))
    def top(px):
        i=int(np.clip(round(px),0,W-1));j=int(round(y))
        if not mask[j,i]:
            hits=np.flatnonzero(mask[:,i])
            if not len(hits):return y-r
            j=int(hits[np.argmin(np.abs(hits-y))])
        while j>0 and mask[j-1,i]:j-=1
        return float(j)
    d=max(1.,r*.4)
    y0=top(x);slope=(top(x+d)-top(x-d))/(2*d)
    slope=float(np.clip(slope,-.75,.75))
    cross=np.array([1.,slope],np.float32);cross/=np.linalg.norm(cross)
    return np.array([x,y0],np.float32),np.array([-cross[1],cross[0]],np.float32)

def flow(a,b):
    # The native atlas is small and already contact-registered. Dense
    # bidirectional transport is computed once per source pair, never per role.
    window=max(5,(min(a.shape)//4)|1)
    return cv2.calcOpticalFlowFarneback(a,b,None,.5,2,window,3,5,1.2,0)

def sample(a,p):
    q=np.asarray(p,np.float32).reshape(1,1,2)
    return cv2.remap(a,q,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)[0,0]

def transport(prior,previous,previous_prior,back,forward,grid):
    coords=grid+back
    def warp(a):return cv2.remap(a,coords,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    oldalpha=warp(previous_prior['alpha'])
    error=np.linalg.norm(back+warp(forward),axis=2)
    photo=np.abs(prior['gray'].astype(np.float32)-warp(previous_prior['gray']).astype(np.float32))/255
    overlap=(oldalpha>.5)&(prior['alpha']>.5)
    noise=max(1/255,float(np.median(photo[overlap])) if overlap.any() else 1/255)
    conf=np.exp(-error**2/(1+np.linalg.norm(back,axis=2)))*np.exp(-photo/(noise+1/255))*oldalpha*prior['alpha']
    old=warp(previous['field'])
    # Prior anchoring prevents sequential flow drift and handles newly
    # exposed body surfaces. A transported texel never crosses empty space.
    delta=old[...,:2]-prior['field'][...,:2]
    discrepancy=np.linalg.norm(delta,axis=2)
    conf/=1+discrepancy
    blend=conf/(1+conf)
    field=prior['field'].copy()
    field[...,:2]+=delta*blend[...,None]
    # The current silhouette remains authoritative for material coverage.
    out={**prior,'field':field}
    for key in ('head','torso'):
        p=previous[key]
        predicted=p+sample(forward,p)
        weight=float(sample(conf,predicted))
        out[key]=(prior[key]+weight*predicted)/(1+weight)
    weight=float(sample(conf,out['head']))
    out['radius']=(prior['radius']+weight*previous['radius'])/(1+weight)
    out['front']=(prior['front']+weight*previous['front'])/(1+weight)
    return out

def registered_poses(c,wanted):
    # Canonical source order is shared by aliases, reversed transitions and
    # all six characters. Bidirectional estimates avoid one-sided lag.
    sequence=list(dict.fromkeys(c['sequence']))
    first=canvas(c,sequence[0])[0]
    yy,xx=np.indices((first.height,first.width),dtype=np.float32)
    grid=np.stack((xx,yy),axis=-1)
    geometries=[geometry(canvas(c,i)[0],xx,yy) for i in sequence]
    pairs=[(flow(a['gray'],b['gray']),flow(b['gray'],a['gray'])) for a,b in zip(geometries,geometries[1:])]
    path=head_path(geometries,pairs)
    priors=[anatomy(g,g['candidates'][i],g['evidence'][i],xx,yy) for g,i in zip(geometries,path)]
    forward={};previous=priors[0]
    if sequence[0] in wanted:forward[sequence[0]]=previous
    for k,(f,b) in enumerate(pairs,1):
        previous=transport(priors[k],previous,priors[k-1],b,f,grid)
        if sequence[k] in wanted:forward[sequence[k]]=previous
    previous=priors[-1]
    for k in range(len(sequence)-1,-1,-1):
        if k<len(sequence)-1:
            f,b=pairs[k]
            previous=transport(priors[k],previous,priors[k+1],f,b,grid)
        i=sequence[k]
        if i not in wanted:continue
        a=forward.pop(i)
        pose={key:(a[key]+previous[key])*.5 for key in ('field','head','torso','radius','front')}
        pose['crown'],pose['axis']=crown(geometries[k],pose['head'],pose['radius'])
        yield i,pose

# Character identity is expressed in material coordinates, never independent
# animation transforms. Local cloth detail inherits the native illumination.
FABRIC={
    'cosmos':(37,49,78),'works':(73,102,133),'contributions':(205,105,43),
    'impact':(130,37,57),'evolution':(83,119,66),'about':(62,68,82)
}
def garment(role,u,t,front,palette):
    base=mix(FABRIC[role],palette,.5) if palette else FABRIC[role];absu=np.abs(u)/(1-.16*np.clip((2*t-1)**2,0,1))
    if role=='works':
        alpha=band(t,.27,.84,.05)*smooth(1.06,.83,absu)
        warp=1-smooth(.13,.24,np.abs((u*3+.5)%1-.5))
        weft=1-smooth(.10,.22,np.abs((t*7+.5)%1-.5))
        color=mix(base,(31,48,67),warp*.68)
        color=mix(color,(174,159,131),weft*.54)
        seam=(1-smooth(.035,.075,absu))*front
        color=mix(color,(205,211,207),seam*.8)
        pocket=band(t,.48,.65,.022)*band(u,.20,.52,.035)*front
        color=mix(color,(49,70,94),pocket*.45)
        pen=band(t,.40,.55,.02)*band(u,.39,.46,.025)*front
        return mix(color,(218,224,223),pen),alpha
    if role=='cosmos':
        opening=smooth(.12,.31,absu)*front+(1-front)
        alpha=band(t,.22,.76,.045)*opening*smooth(1.03,.80,absu)
        edge=1-smooth(.018,.055,np.abs(t-.25))
        star=(1-smooth(.025,.075,np.abs((u*2.2+.5)%1-.5)))*(1-smooth(.02,.08,np.abs((t*6+.5)%1-.5)))
        return mix(base,(183,197,226),np.maximum(edge*.7,star)),alpha
    if role=='contributions':
        scarf=band(t,.23,.38,.035)*smooth(1.05,.80,absu)
        tail=band(t,.34,.68,.04)*smooth(.28,.10,np.abs(u-.42+(t-.34)*.5))
        strap=band(t,.36,.77,.03)*smooth(.09,.035,np.abs(u-(t-.54)*2.0))
        bag=band(t,.59,.76,.035)*smooth(.28,.19,np.abs(u-.42))
        color=mix(base,(240,174,94),1-smooth(.018,.045,np.abs(t-.25)))
        use_strap=(strap>scarf)&(strap>tail)
        use_bag=(bag>scarf)&(bag>tail)&(bag>=strap)
        color=np.where(use_strap[...,None],(91,62,37),color)
        color=np.where(use_bag[...,None],(123,83,51),color)
        return color,np.maximum.reduce([scarf,tail,strap,bag])
    if role=='impact':
        alpha=band(t,.23,.78,.035)*(smooth(.15,.34,absu)*front+(1-front))*smooth(1.04,.81,absu)
        trim=1-smooth(.025,.065,np.abs(t-.25))
        clasp=(1-smooth(.11,.18,np.hypot(u,(t-.32)*2.5)))*front
        return mix(base,(225,185,82),np.maximum(trim*.85,clasp)),np.maximum(alpha,clasp)
    if role=='evolution':
        bib=band(t,.43,.77,.04)*smooth(.73,.57,absu)
        straps=band(t,.26,.53,.03)*smooth(.15,.06,np.abs(absu-.44))
        pocket=band(t,.56,.69,.025)*smooth(.32,.24,absu)
        color=mix(base,(136,161,104),pocket*.8)
        color=mix(color,(221,190,115),band(t,.45,.49,.015)*straps)
        return color,np.maximum(bib,straps)
    alpha=band(t,.29,.78,.04)*smooth(.99,.79,absu)
    opening=(1-smooth(.08,.28,absu))*front*(1-smooth(.45,.65,t))
    bow=band(t,.27,.35,.02)*smooth(.29,.19,absu)*front
    pin=(1-smooth(.06,.11,np.abs(u+.38)+np.abs(t-.43)*2.5))*front
    color=mix(base,(223,216,198),opening)
    color=mix(color,(108,43,61),bow)
    return mix(color,(217,189,121),pin),alpha

def dress(im,role,pose,palette):
    rgb=np.asarray(im,dtype=np.float32)
    lum=rgb[...,:3]@np.array([.3,.6,.1],np.float32)
    u,t,support=np.moveaxis(pose['field'],-1,0)
    color,coverage=garment(role,u,t,pose['front'],palette)
    # Preserve compact foreground hands, facial details and the alpha contour.
    # Broad original illumination still shapes every woven or embroidered texel.
    alpha=rgb[...,3]/255
    # Source shadows modulate fabric illumination, not cut holes in it.
    # Only the compact dark paws and facial details are foreground skin.
    occlusion=cv2.GaussianBlur(smooth(58,112,lum),(0,0),.55)
    coverage=np.clip(coverage*support*occlusion,0,1)
    body=(support>.8)&(alpha>.8)
    reference=max(1.,float(np.median(lum[body])) if body.any() else float(lum.max()))
    shade=np.clip(lum/reference,.36,1.32)
    cloth=np.clip(color*shade[...,None],0,255)
    out=rgb.copy()
    out[...,:3]=mix(rgb[...,:3],cloth,coverage)
    out=Image.fromarray(np.rint(out).astype(np.uint8),'RGBA')
    if role not in ('cosmos','impact','evolution'):return out
    # The crown is a tracked head-local contact point. All ornaments have
    # visible attachment bases and remain close to the native head silhouette.
    hx,hy=pose['crown'];ax,ay=pose['axis'];bx,by=ay,-ax
    r=pose['radius'];S=3
    layer=Image.new('RGBA',(im.width*S,im.height*S));d=ImageDraw.Draw(layer)
    def xy(u,v):return (round((hx+bx*u+ax*v)*S),round((hy+by*u+ay*v)*S))
    def line(points,color,width=1):
        d.line([xy(*p) for p in points],fill=color,width=max(1,round(width*S)),joint='curve')
    def poly(points,color):d.polygon([xy(*p) for p in points],fill=color)
    if role=='cosmos':
        line([(math.cos(a)*r*.9,.24*r-math.sin(a)*r*.35) for a in [i*math.pi/12 for i in range(13)]],(158,170,199,255),.8)
        u,v=r*.55,-r*.30;k=r*.40
        poly([(u,v-k),(u+k*.25,v-k*.23),(u+k,v),(u+k*.25,v+k*.23),(u,v+k),(u-k*.25,v+k*.23),(u-k,v),(u-k*.25,v-k*.23)],(224,219,244,255))
    elif role=='impact':
        for sign in (-1,1):
            line([(sign*r*.22,r*.10),(sign*r*.66,r*.08),(sign*r*.93,-r*.34)],(150,109,39,255),.75)
            for k in range(3):
                a=sign*r*(.37+k*.20);b=r*(.08-k*.10)
                poly([(a,b),(a+sign*r*.30,b-r*.27),(a+sign*r*.11,b+r*.05)],(238,198,86,255))
    else:
        line([(0,r*.20),(0,-r*.80)],(58,104,44,255),.9)
        poly([(0,-r*.48),(-r*.58,-r*.98),(-r*.61,-r*.51)],(116,163,77,255))
        poly([(0,-r*.52),(r*.60,-r*1.03),(r*.50,-r*.50)],(76,134,55,255))
    return Image.alpha_composite(out,layer.resize(im.size,Image.Resampling.LANCZOS))

# A single registered frame per source, pose and character, regardless of
# language, theme, viewport, or aliases of the same source sequence.
dressed={}
def registered(role,name,i,pose=None,palette=None):
    c=clips[name]
    key=(role,tuple(palette or ()),c['file'],i)
    if key in dressed:return dressed[key]
    if role=='native':value=(native_frame(c,i),c['x'],c['y'])
    else:
        frame,x,y=canvas(c,i)
        value=(dress(frame,role,pose,palette),x,y)
    dressed[key]=value
    return value

def encode(item):
    key,request=item
    role,name,indices=request['role'],request['name'],request['indices']
    c=clips[name]
    frames=[registered(role,name,i,palette=request["palette"]) for i in indices]
    # A shared contact-registered bounding rectangle, not independently
    # re-centered crops. Keep a transparent texel guard against filtering.
    bounds=[(im.getbbox(),x,y) for im,x,y in frames]
    valid=[(box,x,y) for box,x,y in bounds if box]
    if not valid:return key,None
    x=min(X+box[0] for box,X,Y in valid)-1;y=min(Y+box[1] for box,X,Y in valid)-1
    X=max(X+box[2] for box,X,Y in valid)+1;Y=max(Y+box[3] for box,X,Y in valid)+1
    # Do not exceed the native global swept envelope, including its guard.
    x=max(left,x);y=max(top,y);X=min(right,X);Y=min(bottom,Y)
    w,h=X-x,Y-y
    n=len(frames)
    columns=min(range(1,n+1),key=lambda c:(c*math.ceil(n/c),c*w+math.ceil(n/c)*h))
    rows=math.ceil(n/columns)
    if columns*w>16383 or rows*h>16383:
        columns=max(1,math.ceil(math.sqrt(n*h/w)));rows=math.ceil(n/columns)
    atlas=Image.new('RGBA',(columns*w,rows*h))
    for j,(im,fx,fy) in enumerate(frames):
        # Clip the source to exactly one cell. Transparent guard pixels
        # cannot leak into neighbors even for a cropped registered frame.
        cell=im.crop((x-fx,y-fy,X-fx,Y-fy))
        atlas.paste(cell,((j%columns)*w,(j//columns)*h))
    buf=io.BytesIO();atlas.save(buf,'WEBP',lossless=True,method=4,exact=False)
    data=buf.getvalue()
    if role!='native':
        # The costume is newly authored art. Select an efficient high-quality
        # encoding only when alpha is exact and every cell remains within
        # one quarter of the registered 4-bit appearance descriptor step.
        # Original uncostumed sprites are never re-encoded lossily.
        candidate=io.BytesIO()
        atlas.save(candidate,'WEBP',quality=90,alpha_quality=100,method=4,exact=False)
        packed=candidate.getvalue()
        if len(packed)<len(data):
            decoded=Image.open(io.BytesIO(packed)).convert('RGBA')
            alpha=atlas.getchannel('A')
            if ImageChops.difference(alpha,decoded.getchannel('A')).getbbox() is None:
                tolerance=255/15/4
                error=Image.merge('RGB',[ImageChops.multiply(ImageChops.difference(a,b),alpha) for a,b in zip(atlas.convert('RGB').split(),decoded.convert('RGB').split())])
                accepted=True
                for j in range(n):
                    q=(j%columns*w,j//columns*h,(j%columns+1)*w,(j//columns+1)*h)
                    if max(ImageStat.Stat(error.crop(q)).rms)>tolerance:
                        accepted=False;break
                if accepted:data=packed
    if role=='native':
        original=(ROOT/'assets/naiwa'/c['file']).stat().st_size
        # Never regress native transport or decode footprint to obtain a
        # sparse atlas. It must be a strict win in both dimensions.
        if len(data)>=original or atlas.width*atlas.height>=c['columns']*c['w']*c['rows']*c['h']:
            return key,None
    return key,{'file':role+'-'+name+'-'+key+'.webp','x':x,'y':y,'w':w,'h':h,'columns':columns,'rows':rows,
                'index':{i:j for j,i in enumerate(indices)},'uri':'data:image/webp;base64,'+base64.b64encode(data).decode('ascii')}

# Compile all material fields once, then share them across the six outfits.
requests={}
for request in demand.values():
    name,role=request['name'],request['role']
    palette=tuple(request['palette'] or ())
    c=clips[name]
    for i in request['indices']:
        if role=='native':registered(role,name,i,palette=palette)
        else:requests.setdefault(c['file'],{}).setdefault(i,set()).add((role,palette))
canonical={}
for name,c in clips.items():
    if c['file'] not in canonical or len(c['sequence'])>len(clips[canonical[c['file']]]['sequence']):
        canonical[c['file']]=name
for file,wanted in requests.items():
    name=canonical[file]
    for i,pose in registered_poses(clips[name],wanted):
        for role,palette in wanted[i]:registered(role,name,i,pose,palette)
workers=min(len(demand) or 1,os.process_cpu_count() if hasattr(os,'process_cpu_count') else os.cpu_count() or 1,int(os.environ.get('UV_THREADPOOL_SIZE','4')))
with ThreadPoolExecutor(max_workers=max(1,workers)) as pool:
    result=dict(pool.map(encode,demand.items()))
json.dump(result,sys.stdout,separators=(',',':'))
