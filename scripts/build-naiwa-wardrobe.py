"""Compile pose-registered wardrobe sprites from the selected native frames.

The source body is not regenerated. Garment coordinates are measured in each
frame's longitudinal/transverse body space; source luminance supplies shading.
Only referenced frame indices are packed. A role atlas is a derived delivery
artifact, not a second animation library.
"""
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

def smooth(a, b, x):
    t = max(0., min(1., (x-a)/(b-a)))
    return t*t*(3-2*t)

def band(t, lo, hi, edge):
    return smooth(lo-edge, lo+edge, t)*(1-smooth(hi-edge, hi+edge, t))

def mix(a,b,t):
    return tuple(round(x+(y-x)*t) for x,y in zip(a,b))

def native_frame(c, i):
    if c['file'] not in sources:
        sources[c['file']] = Image.open(ROOT/'assets/naiwa'/c['file']).convert('RGBA')
    x=i%c['columns']*c['w']; y=i//c['columns']*c['h']
    return sources[c['file']].crop((x,y,x+c['w'],y+c['h']))

def landmarks(im):
    # The source mascot is yellow. Distinct dark eyes and the silhouette
    # supply a soft head observation rather than a fixed screen anchor.
    pts=[(x,y,r,g,b,a) for y in range(im.height) for x in range(im.width)
         for r,g,b,a in [im.getpixel((x,y))] if a>48]
    if not pts: return None
    l=min(p[0] for p in pts);r=max(p[0] for p in pts)
    t=min(p[1] for p in pts);b=max(p[1] for p in pts)
    w=max(1,r-l+1);h=max(1,b-t+1)
    total=sum(p[5] for p in pts)
    cx=sum(p[0]*p[5] for p in pts)/total;cy=sum(p[1]*p[5] for p in pts)/total
    head=[p for p in pts if p[1]<=t+h*.23]
    hw=sum(p[5] for p in head)
    hx=sum(p[0]*p[5] for p in head)/hw;hy=sum(p[1]*p[5] for p in head)/hw
    aspect=smooth(.85,1.65,w/h)
    # In a crawling pose the torso hump can be higher than the head.
    # Eye contrast, lateral distance and the upper-half constraint locate it.
    eyes=[]
    for x,y,R,G,B,A in pts:
        if A<180 or y>t+h*.57 or x<=0 or x>=im.width-1 or y<=0 or y>=im.height-1:continue
        lum=(R*3+G*6+B)/10
        if lum>137:continue
        neighbors=[im.getpixel((x+dx,y+dy)) for dx,dy in [(-1,0),(1,0),(0,-1),(0,1)]]
        surround=sum((v[0]*3+v[1]*6+v[2])/10 for v in neighbors)/4
        if surround<=lum or min(v[3] for v in neighbors)<100:continue
        weight=(surround-lum)*(1+(abs(x-cx)/w)*aspect)
        eyes.append((x,y,weight))
    if eyes:
        weight=sum(p[2] for p in eyes)
        ex=sum(p[0]*p[2] for p in eyes)/weight;ey=sum(p[1]*p[2] for p in eyes)/weight
        # A soft mixture avoids jumping between the two eyes.
        hx=hx*(1-aspect)+ex*aspect
        hy=hy*(1-aspect)+(ey-h*.10)*aspect
    dx,dy=cx-hx,cy-hy
    length=max(1,math.hypot(dx,dy))
    ax,ay=dx/length,dy/length
    # Ensure the body axis does not collapse or flip when the eye is occluded.
    if dy<0 and aspect<.5: ax,ay=0.,1.
    bx,by=ay,-ax
    p0=min((x-hx)*ax+(y-hy)*ay for x,y,*_ in pts)
    p1=max((x-hx)*ax+(y-hy)*ay for x,y,*_ in pts)
    width=max(1,max(abs((x-cx)*bx+(y-cy)*by) for x,y,*_ in pts))
    return pts,(hx,hy,cx,cy,ax,ay,bx,by,p0,max(1,p1-p0),width,aspect)

# Colors encode the agreed character design, not independent behavior logic.
FABRIC={
    'cosmos':(37,49,78),'works':(73,102,133),'contributions':(205,105,43),
    'impact':(130,37,57),'evolution':(83,119,66),'about':(62,68,82)
}
def garment(role,u,t,side,palette):
    """Return material RGB and coverage in body coordinates."""
    base=mix(FABRIC[role],palette,0.5) if palette else FABRIC[role]
    if role=='works':
        alpha=band(t,.30,.80,.045)*smooth(.96,.72,abs(u))
        # Dark warp and light weft intersect as a small woven plaid.
        warp=1-smooth(.13,.24,abs((u*3+.5)%1-.5))
        weft=1-smooth(.10,.22,abs((t*7+.5)%1-.5))
        color=mix(base,(31,48,67),warp*.68)
        color=mix(color,(174,159,131),weft*.54)
        if abs(u)<.055 and side<.75:color=(205,211,207)
        return color,alpha
    if role=='cosmos':
        # Indigo short mantle with open front and tiny silver embroidery.
        opening=smooth(.12,.31,abs(u))*(1-side)+side
        alpha=band(t,.22,.76,.045)*opening*smooth(1.03,.76,abs(u))
        edge=1-smooth(.018,.055,abs(t-.25))
        star=(1-smooth(.025,.075,abs((u*2.2+.5)%1-.5)))*(1-smooth(.02,.08,abs((t*6+.5)%1-.5)))
        return mix(base,(183,197,226),max(edge*.7,star)),alpha
    if role=='contributions':
        scarf=band(t,.23,.38,.035)*smooth(1.05,.78,abs(u))
        tail=band(t,.34,.68,.04)*smooth(.28,.10,abs(u-.42+(t-.34)*.5))
        strap=band(t,.36,.77,.03)*smooth(.09,.035,abs(u-(t-.54)*2.0))
        bag=band(t,.59,.76,.035)*smooth(.28,.19,abs(u-.42))
        if bag>scarf and bag>tail:return (123,83,51),bag
        if strap>scarf and strap>tail:return (91,62,37),strap
        return mix(base,(240,174,94),1-smooth(.018,.045,abs(t-.25))),max(scarf,tail)
    if role=='impact':
        alpha=band(t,.23,.78,.035)*(smooth(.15,.34,abs(u))*(1-side)+side)*smooth(1.04,.78,abs(u))
        trim=1-smooth(.025,.065,abs(t-.25))
        clasp=(1-smooth(.11,.18,math.hypot(u,(t-.32)*2.5)))
        return mix(base,(225,185,82),max(trim*.85,clasp)),max(alpha,clasp)
    if role=='evolution':
        bib=band(t,.43,.77,.04)*smooth(.73,.57,abs(u))
        straps=band(t,.26,.53,.03)*smooth(.15,.06,abs(abs(u)-.44))
        pocket=band(t,.56,.69,.025)*smooth(.32,.24,abs(u))
        color=mix(base,(136,161,104),pocket*.8)
        color=mix(color,(221,190,115),band(t,.45,.49,.015)*straps)
        return color,max(bib,straps)
    # Charcoal waistcoat, ivory shirt opening and a wine-colored bow tie.
    alpha=band(t,.29,.78,.04)*smooth(.95,.74,abs(u))
    opening=(1-smooth(.08,.28,abs(u)))*(1-side)*(1-smooth(.45,.65,t))
    bow=band(t,.27,.35,.02)*smooth(.29,.19,abs(u))*(1-side)
    color=mix(base,(223,216,198),opening)
    color=mix(color,(108,43,61),bow)
    return color,alpha

def dress(im,role,palette):
    lm=landmarks(im)
    if lm is None:return im
    pts,(hx,hy,cx,cy,ax,ay,bx,by,p0,extent,width,side)=lm
    out=im.copy();pixels=out.load()
    for x,y,R,G,B,A in pts:
        u=((x-cx)*bx+(y-cy)*by)/width
        t=((x-hx)*ax+(y-hy)*ay-p0)/extent
        color,coverage=garment(role,u,t,side,palette)
        # Preserve source shadows, fingers, face and the exact alpha contour.
        lum=(R*3+G*6+B)/10
        coverage*=smooth(68,116,lum)
        if coverage<=0:continue
        shade=.51+.62*min(1.,lum/225)
        cloth=tuple(min(255,round(v*shade)) for v in color)
        pixels[x,y]=(*mix((R,G,B),cloth,coverage*.96),A)
    # External accessories are registered to the measured head, in the
    # source frame's coordinate system, and clipped by the global envelope.
    # The original head and eye pixels remain visible.
    S=3;layer=Image.new('RGBA',(im.width*S,im.height*S));d=ImageDraw.Draw(layer)
    def xy(u,v):return (round((hx+bx*u+ax*v)*S),round((hy+by*u+ay*v)*S))
    def line(points,color,width=1):
        d.line([xy(*p) for p in points],fill=color,width=max(1,round(width*S)),joint='curve')
    def poly(points,color):d.polygon([xy(*p) for p in points],fill=color)
    # Character accessories scale with the measured transverse body width.
    r=max(2.2,width*.34)
    if role=='cosmos':
        # Open silver arc and a star on the crest, not a helmet or spacesuit.
        line([(math.cos(a)*r*1.25,-r*.70+math.sin(a)*r*.32) for a in [i*math.pi/12 for i in range(13)]],(204,215,238,235),.8)
        poly([(r*1.03,-r*1.15),(r*1.16,-r*.8),(r*1.48,-r*.70),(r*1.16,-r*.57),(r*1.03,-r*.23),(r*.9,-r*.57),(r*.58,-r*.70),(r*.9,-r*.8)],(224,219,244,245))
    elif role=='impact':
        # Small open laurel, gold leaves outside the eyes.
        for sign in (-1,1):
            line([(sign*r*.45,-r*.30),(sign*r*.85,-r*.65),(sign*r*1.02,-r*1.06)],(172,119,35,255),.8)
            for k in range(3):
                u=sign*r*(.48+k*.19);v=-r*(.33+k*.25)
                poly([(u,v),(u+sign*r*.38,v-r*.23),(u+sign*r*.16,v+r*.11)],(238,198,86,255))
    elif role=='evolution':
        line([(0,-r*.10),(0,-r*.92)],(58,104,44,255),1.15)
        poly([(0,-r*.58),(-r*.78,-r*1.14),(-r*.75,-r*.55)],(116,163,77,255))
        poly([(0,-r*.68),(r*.83,-r*1.17),(r*.63,-r*.48)],(76,134,55,255))
    elif role=='works':
        # Pen clipped to the shirt (wearable, never a floating prop).
        u=width*.44;v=extent*.42
        line([(u,v),(u,v+extent*.13)],(211,218,220,240),.9)
    elif role=='about':
        # Fine lapel pin, no tall hat that obscures the face.
        u=-width*.39;v=extent*.37
        poly([(u,v-1.5),(u+1.5,v),(u,v+1.5),(u-1.5,v)],(217,189,121,255))
    return Image.alpha_composite(out,layer.resize(im.size,Image.Resampling.LANCZOS))

# Cache every registered garment frame once, independent of the number of
# surfaces or responsive variants requesting it.
dressed={}
def registered(role,name,i,palette=None):
    c=clips[name]
    key=(role,tuple(palette or []),c['file'],i)
    if key in dressed:return dressed[key]
    if role=='native':
        value=(native_frame(c,i),c['x'],c['y'])
    else:
        x=max(left,c['x']-pad);y=max(top,c['y']-pad)
        X=min(right,c['x']+c['w']+pad);Y=min(bottom,c['y']+c['h']+pad)
        frame=Image.new('RGBA',(X-x,Y-y))
        frame.paste(native_frame(c,i),(c['x']-x,c['y']-y))
        value=(dress(frame,role,palette),x,y)
    dressed[key]=value
    return value

def encode(item):
    key,request=item
    role,name,indices=request['role'],request['name'],request['indices']
    c=clips[name]
    frames=[registered(role,name,i,request['palette']) for i in indices]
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

# Materialize shared source frames before parallel lossless encoding.
# Worker count follows the available process resources and existing I/O policy.
for request in demand.values():
    for i in request['indices']:registered(request['role'],request['name'],i,request['palette'])
workers=min(len(demand) or 1,os.process_cpu_count() if hasattr(os,'process_cpu_count') else os.cpu_count() or 1,int(os.environ.get('UV_THREADPOOL_SIZE','4')))
with ThreadPoolExecutor(max_workers=max(1,workers)) as pool:
    result=dict(pool.map(encode,demand.items()))
json.dump(result,sys.stdout,separators=(',',':'))
