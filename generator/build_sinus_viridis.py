"""Build Sinus Viridis from an authored coastline, ridge lines and waterways."""

from collections import Counter
import json
import math
from pathlib import Path
import shutil
import struct

import numpy as np
from PIL import Image, ImageDraw

import generate_sinus_viridis as native
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import distance_transform_edt, gaussian_filter, label, maximum_filter
from native_io import db, attributes, element, end, replace, sparse_encode, sparse_decode
import rda_writer


BASE, WORK, ORIGINAL, SIZE, STEM, TARGET = (native.BASE, native.WORK, native.ORIGINAL,
                                            native.SIZE, native.STEM, native.TARGET)
OUT = BASE / 'Sinus Viridis 1.3'
MOD = OUT / '[Map] Sinus Viridis (TAMPER)'
PATH = f'data/sinus_viridis/cape/{STEM}/{STEM}.a7m'
DEST = MOD / Path(PATH).parent
GD = DEST / '_gamedata' / STEM
REFERENCE = next((WORK/'xl04-reference').rglob(STEM+'.a7m')).parent
ASSETS = REFERENCE / '_gamedata' / STEM
META_SCHEMA = next((WORK/'xl04-zz_patchfiles_300.rda').rglob(STEM+'.a7minfo'))

COAST = np.array([
    (135,91),(153,75),(179,77),(193,90),(220,91),(245,104),
    (270,95),(298,96),(320,110),(348,104),(374,110),(395,116),(418,109),
    (438,124),(437,142),(423,152),(398,152),(378,167),(381,188),(395,206),
    (404,226),(407,245),(392,266),(389,286),(376,301),(394,320),
    (394,343),(389,362),(376,381),(369,401),(334,407),(310,420),
    (280,413),(262,398),(235,402),(219,389),(192,391),(170,410),
    (141,423),(111,414),(94,402),(67,407),(48,393),(54,375),(83,367),
    (105,347),(128,337),(154,329),(179,310),(181,292),(173,276),
    (160,263),(139,258),(132,237),(132,212),(122,184),(125,159),
    (115,144),(122,122),(129,114),(135,91),
], dtype=float)
RIDGE_NORTH = [(154,133,27,44),(178,125,37,46),(207,132,44,49),
               (231,145,39,47),(255,142,32,42),(281,150,26,36),(317,139,24,34)]
RIDGE_CAPE = [(86,385,12,24),(111,383,18,28),(140,366,24,30),
              (168,354,27,31),(192,347,21,31),(222,341,11,27)]
RIDGE_EAST = [(342,359,19,25),(357,370,20,22),(361,386,15,20)]
RIVER_MAIN = [(224,150,24),(238,174,19),(248,195,15.4),(238,220,12.3),
              (247,247,9.6),(279,263,7.0),(299,276,5.4),(320,284,4.2),
              (349,285,2.5),(373,301,.8),(390,311,.1),(423,313,0),(454,312,-.15)]
RIVER_TRIBUTARY = [(171,172,18.3),(188,184,16.4),(195,199,14.5),
                   (203,218,13.1),(223,225,12.2),(240,232,11.4)]
BEACHES = ((138,222,46,23),(399,216,41,23),(299,415,61,19),(138,411,48,17))


def curve(points, samples, closed=False):
    points = np.array(points, dtype=float)
    step = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1))]
    u = np.linspace(0., step[-1], samples)
    if closed:
        return CubicSpline(step, points, bc_type='periodic')(u)
    xy = CubicSpline(step, points[:, :2], bc_type='natural')(u)
    return np.column_stack((xy, PchipInterpolator(step, points[:, 2])(u))) if points.shape[1] == 3 else xy


def nearest_points(path, x, z):
    from scipy.spatial import cKDTree
    dist, ids = cKDTree(path[:, :2]).query(np.column_stack((x.ravel(), z.ravel())))
    return dist.reshape(x.shape), ids.reshape(x.shape)


def raster(coast):
    image = Image.new('1', (SIZE*2+1, SIZE*2+1))
    ImageDraw.Draw(image).polygon([tuple(p*2) for p in coast], fill=1)
    return np.asarray(image, dtype=bool)


def ridge(points, x, z, geology):
    plan = np.asarray(points, dtype=float)
    path = curve(plan[:, :3], 95)
    distance, ids = nearest_points(path, x, z)
    station = ids / (len(path)-1)
    width = np.interp(station, np.linspace(0, 1, len(plan)), plan[:, 3])
    side = np.maximum(distance/(width*.76), .001)
    summit = path[:, 2][ids]
    # Wide talus slopes lead into the gradual foothills. The narrow upper
    # strata follow the ridge and its gullies.
    strata = np.exp(-side**1.75)*.72 + np.exp(-(side/.50)**2)*.28
    return summit*strata*(.89+.15*geology+.045*np.sin(station*37+side*9))


def design_terrain():
    z, x = np.mgrid[:1025, :1025]*.5
    shore = curve(COAST, 1550, closed=True)
    distance = native.signed_distance(raster(shore))
    noise = np.random.default_rng(3765).standard_normal(x.shape)
    broad = gaussian_filter(noise, 13.)
    broad /= broad.std()
    medium = gaussian_filter(noise, 4.)
    medium /= medium.std()
    fine = gaussian_filter(noise, 1.65)
    fine /= fine.std()
    distance += .75*broad + .32*medium + .14*fine
    sand_bays = np.maximum.reduce([np.exp(-((x-cx)/rx)**2-((z-cz)/rz)**2)
                                  for cx,cz,rx,rz in BEACHES])
    cliff = native.smooth((.51-sand_bays)/.49)
    geology = np.clip(.51+.14*broad+.085*medium+.06*fine, .1, .93)
    mountain = np.maximum.reduce([ridge(plan,x,z,geology) for plan in (RIDGE_NORTH,RIDGE_CAPE,RIDGE_EAST)])
    main = curve(RIVER_MAIN, 460)
    branch = curve(RIVER_TRIBUTARY, 210)
    dm, im = nearest_points(main,x,z)
    dt, it = nearest_points(branch,x,z)
    main_water = main[im,2]
    branch_water = branch[it,2]
    widths = np.interp(im/(len(main)-1), (0,.25,.64,.88,1), (1.0,2.2,3.15,4.2,5.5))
    w_branch = .85+1.15*(it/(len(branch)-1))
    dj = np.minimum(dm-widths,dt-w_branch)
    channel = (dj<0)
    left = -37.0
    right = 40.0
    best = None
    for _ in range(24):
        offset = (left+right)*.5
        d=distance-offset*(1-.79*sand_bays)
        # Short dedicated sand beaches alternate with short rocky shelves.
        # The shelf leads to a single elevated building plateau with wide ramps.
        low = np.clip(np.minimum(d,0)*.118,-18,0)
        shelf = 7.6*native.smooth((d-.2)/(63-22*cliff))*(1-cliff)
        edge = 7.9*native.smooth((d-.4)/13)*cliff
        inland = (mountain*native.smooth((d-4)/37)+(.14*medium+.17*broad)*native.smooth(d/12))
        h=low+shelf+edge+inland
        h-=np.maximum(0,-d)*.10*cliff
        # The drainage basin shapes the surrounding 20-40 metres. Define the
        # bed from the water surface and grade the banks separately.
        m_bank = main_water-.94+1.35*native.smooth((dm-.25)/(widths+3.7))
        t_bank = branch_water-.61+1.13*native.smooth((dt-.2)/(w_branch+3.0))
        blend_m = native.smooth((28-dm)/24)
        blend_t = native.smooth((17-dt)/13)
        h = (1-blend_m)*h+blend_m*(m_bank+np.minimum(dm/30,.69))
        h = (1-blend_t)*h+blend_t*(t_bank + np.minimum(dt/27,.46))
        drainage = native.smooth((x-369)/25)*native.smooth((16-dm)/8)
        h=(1-drainage)*h+drainage*np.minimum(h,m_bank)
        h=np.rint(np.clip(h,-23,85)*128)/128
        hc=h[1::2,1::2]
        grade=np.hypot(*np.gradient(h,.5))
        steep=maximum_filter(grade,size=3)[1::2,1::2]>.24
        banks=(dj[1::2,1::2]<1.1)&(hc>0)
        eligible=(hc>0)&~steep&~banks
        groups,_=label(eligible)
        populations=np.bincount(groups.ravel());populations[0]=0
        # The two banks belong to the same city area. Include accessible land
        # on either side of the crossings, excluding stranded scree pockets.
        order=np.argsort(populations)[::-1][:10]
        large=order[populations[order]>220]
        build=np.isin(groups,large)
        count=int(build.sum())
        if count>=TARGET and (best is None or count<best[0]):
            best=(count,h,build,d)
        if count==TARGET:
            break
        if count>TARGET:
            left=offset
        else:
            right=offset
    assert best is not None and best[0]-TARGET<=40, None if best is None else best[0]
    count,h,build,d=best
    # Rasterisation occasionally changes two coast cells per step. Remove
    # the surplus only at the outer rim of the eligible land area.
    if count!=TARGET:
        from scipy.ndimage import minimum_filter
        edge_ids=np.flatnonzero(build&~minimum_filter(build,size=3)&(dj[1::2,1::2]>4))
        chosen=edge_ids[np.argsort(h[1::2,1::2].ravel()[edge_ids])[:count-TARGET]]
        build.flat[chosen]=False
    assert build.sum()==TARGET
    return h,build,d,x,z,sand_bays,geology,broad,medium,dj,channel,main,branch


def marine_zones(terrain):
    h,build,_,_,_,sand,*_=terrain
    dry=h[1::2,1::2]
    water=(dry<=0)&(dry>=-4.5)&(sand[1::2,1::2]>.125)
    groups,_=label(water)
    sizes=np.bincount(groups.ravel());sizes[0]=0
    eligible=np.flatnonzero(sizes>390)
    water=np.isin(groups,eligible)
    blocked=maximum_filter(dry>.03,size=3)
    ocean,_=label(~blocked)
    return water,blocked,ocean


def harbour_paths(h, water, blocked, population, build):
    results=[]
    ports=[(137,218,-1.,0.),(391,209,1.,0.),(297,408,0.,1.),(143,405,0.,1.)]
    for px,pz,dx,dz in ports:
        vx,vz=-dz,dx
        arc=[]
        for along in np.linspace(-28,28,13):
            ray=np.linspace(55,-27,165)
            x=px+along*vx+ray*dx
            z=pz+along*vz+ray*dz
            level=native.sample(h,x,z)
            edge=np.flatnonzero((level[:-1]<=.12)&(level[1:]>.12))
            if len(edge):
                index=edge[0]+1
                xx,zz=x[index],z[index]
                row,col=int(zz+9*dz),int(xx+9*dx)
                if water[row,col] and population[int(zz+15*dz),int(xx+15*dx)]==population[0,0]:
                    arc.append((xx,float(level[index]),zz))
        if len(arc)>=3:
            results.append((np.asarray(arc),np.array([dx,dz])))
    assert len(results)>=3, [len(p) for p,_ in results]
    return results


def river_sites(path, stations, h, build, dist):
    result=[]
    for fraction, bank in stations:
        options=[]
        for minor in (0,-.012,.012,-.026,.026):
            i=int((fraction+minor)*(len(path)-1))
            x,z,_=path[i]
            dx,dz=path[i+1,:2]-path[i-1,:2]
            length=math.hypot(dx,dz)
            for side in (bank,-bank):
                nx,nz=-dz/length*side,dx/length*side
                for step in np.arange(2.8,9.1,.5):
                    xx,zz=x+nx*step,z+nz*step
                    y=float(native.sample(h,xx,zz))
                    dry_bank=float(native.sample(dist,xx,zz))
                    if y>0 and -.25<dry_bank<3.1:
                        neighbourhood=build[int(zz)-9:int(zz)+10,int(xx)-9:int(xx)+10].sum()
                        score=neighbourhood-abs(dry_bank-.8)*22-abs(minor)*500+8*(side==bank)
                        if all(math.hypot(xx-p[0],zz-p[2])>8 for p,_ in result):
                            options.append((score,xx,y,zz,nx,nz))
        assert options,(fraction,bank)
        _,xx,yy,zz,nx,nz=max(options,key=lambda p:p[0])
        result.append((np.array([xx,yy,zz]),np.array([-nx,-nz])))
    return result


def mining_sites(terrain):
    h,build,d,_,_,_,_,_,_,dj,*_=terrain
    z,x=np.mgrid[:SIZE,:SIZE]+.5
    gy,gx=np.gradient(h,.5)
    dx,dz=gx[1::2,1::2],gy[1::2,1::2]
    gh=np.hypot(dx,dz)
    dry=h[1::2,1::2]
    walkway=distance_transform_edt(~build)
    good=(d[1::2,1::2]>14)&(dj[1::2,1::2]>11)&(gh>.31)&(gh<1.02)&(dry>11)&(walkway<15)
    anchors=((158,155),(184,163),(208,160),(235,174),(268,171),
             (277,137),(308,153),(143,349),(181,328),(347,355))
    result=[]
    for tx,tz in anchors:
        opinion=np.hypot(x-tx,z-tz)+np.abs(gh-.55)*8+np.abs(walkway-5)*.8
        for point,_ in result:
            opinion=np.where(np.hypot(x-point[0],z-point[2])<12,np.inf,opinion)
        opinion=np.where(good,opinion,np.inf)
        row,col=np.unravel_index(np.argmin(opinion),opinion.shape)
        assert np.isfinite(opinion[row,col])
        result.append((np.array([x[row,col],dry[row,col],z[row,col]]),
                       np.array([dx[row,col],dz[row,col]])/gh[row,col]))
    return result


def entries(meta):
    result={}
    for i,n,b,s in attributes(meta):
        if 'RandomSlotObjects' not in s:
            continue
        if n=='32768':
            asset=int.from_bytes(b,'little')
        elif n=='ObjectId':
            obj=int.from_bytes(b,'little')
        elif n=='Position':
            result[obj]=(asset,i)
    return result


def render_pose(direction, data):
    # The native Direction field is a float angle. Keep each model's authored
    # offset between its placement angle and rotation.
    yaw=round(math.atan2(direction[1],direction[0])/(math.pi/4))%8*math.pi/4
    old=next((struct.unpack('<f',b)[0] for _,n,b,_ in data if n=='Direction'),0.)
    half=-(yaw-old)/2
    a,b,c,d=next((struct.unpack('<ffff',b) for _,n,b,_ in data if n=='Orientation'),(0.,0.,0.,1.))
    k,w=math.sin(half),math.cos(half)
    return struct.pack('<f',yaw),struct.pack('<ffff',w*a+k*c,w*b+k*d,w*c-k*a,w*d-k*b)


def write_shape(doc,data,stop,points,direction,river):
    controls=[i for i,n,b,s in data if n=='p' and 'BezierCurve' in s]
    assert len(controls)>1
    ii=np.linspace(0,len(points)-1,len(controls))
    poses=np.column_stack([np.interp(ii,np.arange(len(points)),points[:,j]) for j in range(3)])
    prev=np.r_[0,np.arange(len(poses)-1)]
    post=np.r_[np.arange(1,len(poses)),len(poses)-1]
    handles=(poses[post]-poses[prev])/6
    index=-1
    for i,n,b,s in data:
        if n=='Position':
            replace(doc,i,struct.pack('<fff',*poses[0]))
        elif n=='Minimum':
            replace(doc,i,struct.pack('<fff',*np.min(poses-handles,axis=0)))
        elif n=='Maximum':
            replace(doc,i,struct.pack('<fff',*np.max(poses+handles,axis=0)))
        elif 'BezierCurve' in s:
            if n=='p':
                index+=1
                replace(doc,i,struct.pack('<fff',*poses[index]))
            elif n in ('i','o'):
                replace(doc,i,struct.pack('<fff',*((-1 if n=='i' else 1)*handles[index])))
            elif n=='d' and not river:
                replace(doc,i,struct.pack('<ff',*direction))
            elif n=='w' and river:
                ratio=index/(len(poses)-1)
                width=np.interp(ratio,[0,.25,.67,.88,1],[1.85,3.9,6.1,8.4,11.0])
                if len(points)<300:
                    width*=.59
                replace(doc,i,struct.pack('<f',float(width)))


def author_objects(game, meta, terrain, ports):
    slot_defs=entries(meta)
    river_ids=[obj for obj,(asset,_) in slot_defs.items() if asset==2969]
    mine_ids=[obj for obj,(asset,_) in slot_defs.items() if asset in (2882,37926)]
    assert len(river_ids)==13 and len(mine_ids)==10
    h,build,_,_,_,_,_,_,_,dj,_,main,branch=terrain
    main_stations=[(.10,1),(.18,-1),(.26,1),(.35,-1),(.42,1),(.49,-1),(.55,1),(.63,-1),(.69,1)]
    tributary_stations=[(.14,1),(.35,-1),(.54,1),(.72,-1)]
    river_positions=river_sites(main,main_stations,h,build,dj)+river_sites(branch,tributary_stations,h,build,dj)
    locations=dict(zip(river_ids+mine_ids,river_positions+mining_sites(terrain)))
    for obj,(point,_) in locations.items():
        replace(meta,slot_defs[obj][1],struct.pack('<fff',*point))
    curves=[main[:,[0,2,1]],branch[:,[0,2,1]]]
    placed=set()
    shape_count=0
    port_count=0
    for index,n,b,s in list(attributes(game)):
        if n!='Data' or s!=('GameSessionManager','AreaManagerData','1'):
            continue
        doc=db.parse(b)
        rows=list(attributes(doc))
        remove=[]
        for i,(kind,tag,_) in enumerate(doc.nodes):
            if kind!='open' or doc.tags.get(tag)!='objects':
                continue
            stop=end(doc,i)
            j=i+1
            while j<stop:
                kind,tag,_=doc.nodes[j]
                if kind!='open' or tag>=32768:
                    j+=1
                    continue
                finish=end(doc,j)
                data=[item for item in rows if j<item[0]<finish]
                obj=next((int.from_bytes(v,'little') for _,name,v,_ in data if name=='ID'),None)
                names={doc.tags.get(t) for k,t,_ in doc.nodes[j:finish] if k=='open'}
                if obj in locations:
                    point,direction=locations[obj]
                    yaw,orientation=render_pose(direction,data)
                    for k,name,v,scope in data:
                        if name=='Position':
                            replace(doc,k,struct.pack('<fff',*point))
                        elif name=='Direction':
                            replace(doc,k,yaw)
                        elif name=='Orientation':
                            replace(doc,k,orientation)
                    placed.add(obj)
                elif 'River' in names and shape_count<len(curves):
                    write_shape(doc,data,finish,curves[shape_count],None,True)
                    shape_count+=1
                elif 'CoastLine' in names and port_count<len(ports):
                    points,direction=ports[port_count]
                    write_shape(doc,data,finish,points,direction,False)
                    port_count+=1
                else:
                    remove.append((j,finish+1))
                j=finish+1
        for start,finish in reversed(remove):
            del doc.nodes[start:finish]
        payload=db.build(doc)
        replace(game,index,payload)
        replace(game,index-1,struct.pack('<I',len(payload)))
    assert placed==set(locations) and port_count==len(ports) and shape_count==2
    return locations


def encode_game(game, terrain, water, blocked, forest, sites):
    h,build,d,x,z,_,_,_,_,dj,channel,main,branch=terrain
    low=h[1::2,1::2]
    river=channel[1::2,1::2]&(low>0)
    crossing=(np.hypot(x-282,z-264)<3.4)|(np.hypot(x-216,z-221)<3.4)
    ford=(crossing&channel)[1::2,1::2]&river
    row,col=np.mgrid[:SIZE,:SIZE]+.5
    work=np.zeros((SIZE,SIZE),dtype=bool)
    for point,_ in sites.values():
        work|=(np.hypot(col-point[0],row-point[2])<4)&(low>0)&~build
    area=np.where(build|water|river|work,8193,np.where((low>0)|blocked,1,0)).astype('<u2')
    for i,n,b,s in list(attributes(game)):
        field=s[-1] if s else ''
        if n=='HeightMap' and field=='HeightMap':
            replace(game,i,np.rint(h*128).astype('<i2').tobytes())
        elif n=='HeightMap' and field=='DisplacementHeightMap':
            replace(game,i,bytes(len(b)))
        elif n=='bits':
            grids={'Water':blocked,'RiverGrid':river,'FordGrid':ford,'TreeMap':forest>0,'HerdGrid':np.zeros_like(river)}
            if field in grids:
                replace(game,i,native.bit_bytes(grids[field]))
    sparse_encode(game,'AreaIDs',area)
    sparse_encode(game,'ForestChunkMap',forest)
    try:
        start,finish=element(game,'HerdAreas')
        del game.nodes[start+1:finish]
    except StopIteration:
        pass
    assert np.array_equal(sparse_decode(game,'AreaIDs'),area)
    return area,river,ford


def paint(terrain):
    h,_,d,x,z,bay,geology,broad,fine,dj,*_=terrain
    grade=np.hypot(*np.gradient(h,.5))
    # Bare rock follows an actual steep face. At the sheltered bays the dune
    # grass fades into a short sand apron, shaped by exposure and water depth.
    stone=native.smooth((gaussian_filter(grade,1.2)-.29)/.42)
    stone*=native.smooth((h+.05)/1.6)
    stone*=1-.77*native.smooth((7-dj)/6)
    limits=1.25+.76*bay+.19*broad+.14*fine
    green=native.smooth((h-limits)/1.30)
    green*=1-.8*native.smooth((3.0-dj)/4)
    foliage=green*native.smooth((broad+.22*fine+.24)/1.6)*.69
    yellow=green*native.smooth((-.65*broad+.28*fine+.36*np.cos(x*.041-z*.061))/.85)*.79
    pebble=native.smooth((7.3-dj)/7.9)*native.smooth((h+.05)/1.1)
    pebble*=.81+.15*geology
    return (green,foliage,yellow,pebble,stone),geology


def make_preview(terrain, channels, forest):
    h,build,d,x,z,bay,geology,broad,fine,_,channel,*_=terrain
    base=np.broadcast_to(np.array([193.,170.,122.]),h.shape+(3,)).copy()
    colors=((133,153,86),(58,98,59),(174,158,101),(167,154,137),(157,144,130))
    for opacity,color in zip(channels,colors):
        base=base*(1-opacity[:,:,None])+np.array(color)*opacity[:,:,None]
    gz,gx=np.gradient(h,.5)
    shadow=(.78+(-gx*.56+gz*.46))/np.sqrt(1+gx*gx+gz*gz)
    tint=(.87+.21*geology)*np.clip(.53+.61*shadow,.55,1.23)
    base*=tint[:,:,None]
    deep=native.smooth((-h+.1)/9)
    sea=(.75+.25*deep[:,:,None])*np.dstack((34+6*geology,110-deep*58,126-deep*53))
    dry=(h>0)
    base=np.where(dry[:,:,None],base,sea)
    base=np.where((channel&dry)[:,:,None],np.array([72.,122.,126.]),base)
    center=base[1::2,1::2]
    center[forest>0]*=(.57,.71,.55)
    picture=Image.fromarray(np.clip(center,0,255).astype('u1')).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    picture.resize((850,850),Image.Resampling.LANCZOS).save(OUT/'Inselvorschau.png')
    return picture


def write_art(preview):
    for name in ('mapimage','gamemapimage','provincemapimage','activemapimage'):
        png=ASSETS/(name+'.png')
        dds=ASSETS/(name+'_0.dds')
        preview.resize(Image.open(png).size,Image.Resampling.LANCZOS).save(GD/png.name)
        native.write(GD/dds.name,native.dds(preview.resize(Image.open(dds).size,Image.Resampling.LANCZOS)))


def bathymetry(render, terrain):
    h,_,_,_,_,_,_,_,_,dj,*_=terrain
    for i,n,b,s in list(attributes(render)):
        if n!='map' or s[-1:] not in [('WaterInfos',),('WaterFlow',)]:
            continue
        width=math.isqrt(len(b)//4)
        z,x=(np.mgrid[:width,:width]+.5)*SIZE/width
        height=native.sample(h,x,z)
        stream=native.sample(dj,x,z)<1.8
        if s[-1]=='WaterInfos':
            water=np.where(height<=0,65535,65280).astype('<u4')
            water[(height>0)&stream]=16776960
        else:
            water=np.full((width,width),0x00ff8080,'<u4')
        replace(render,i,water.tobytes())


def configure_export():
    # Reuse the serializer, full mesh coverage and texture formats from the
    # working export. All samples and placement fields are generated above.
    native.GD=GD
    native.DEST=DEST
    native.OUT=OUT
    native.MATERIAL_IDS=(1,13,23,21,15,7)
    native.MATERIAL_BITS=sum(1<<i for i in native.MATERIAL_IDS)


def main():
    configure_export()
    OUT.mkdir(exist_ok=True)
    GD.mkdir(parents=True,exist_ok=True)
    terrain=design_terrain()
    h,build,d,x,z,sand,_,_,_,dj,channel,main,branch=terrain
    water,blocked,ocean=marine_zones(terrain)
    ports=harbour_paths(h,water,blocked,ocean,build)
    print('Terrain fitted:',int(build.sum()),'dry tiles,',int(water.sum()),'water tiles.',flush=True)
    game,render=native.parse_payloads()
    meta=db.parse(META_SCHEMA.read_bytes())
    sites=author_objects(game,meta,terrain,ports)
    harbour_distance=np.min([np.hypot(x-cx,z-cz) for cx,cz,_,_ in BEACHES],axis=0)
    forest=native.vegetation(render,h,h[1::2,1::2],build,harbour_distance,dj)
    area,river,ford=encode_game(game,terrain,water,blocked,forest,sites)
    channels,field=paint(terrain)
    preview=make_preview(terrain,channels,forest)
    write_art(preview)
    print('Authored terrain:',int(build.sum()),'dry construction tiles,',int(water.sum()),'maritime tiles,',len(ports),'harbours.',flush=True)
    mesh_count=native.export_meshes(h,ASSETS)
    page_count=native.export_pages(h,ASSETS)
    materials=native.export_materials(render,ASSETS,channels)
    tint=native.export_tints(h,field)
    far=np.full(h.shape,1000.)
    native.export_render(render,h,materials,tint,far,far,far)
    bathymetry(render,terrain)
    for i,n,b,s in list(attributes(meta)):
        if n=='SourceMap':
            replace(meta,i,(PATH+'e').replace('/','\\').encode('utf-16-le'))
        elif n=='ActiveMapRect':
            replace(meta,i,struct.pack('<iiii',0,0,SIZE,SIZE))
        elif n=='bits':
            replace(meta,i,bytes([255])*len(b))
    payloads={'gamedata.data':db.build(game),'rd3d.data':db.build(render)}
    binary=rda_writer.write_rda(payloads)
    assert rda_writer.read_rda(binary)==payloads
    native.write(DEST/(STEM+'.a7m'),binary)
    native.write(DEST/(STEM+'.a7minfo'),db.build(meta))
    shutil.copy2(REFERENCE/(STEM+'.a7me'),DEST/(STEM+'.a7me'))
    first,direction=ports[0]
    sx,_,sz=first[len(first)//2]
    dx,dz=direction
    spawn=[int(round((sx+28*dx)/8)*8),int(round((sz+28*dz)/8)*8)]
    if ocean[spawn[1],spawn[0]]!=ocean[0,0]:
        spawn=[int(round((sx+42*dx)/8)*8),int(round((sz+42*dz)/8)*8)]
    assert ocean[spawn[1],spawn[0]]==ocean[0,0]!=0
    stats={'original_terrain_samples_used':0,'buildable_land_tiles':int(build.sum()),
           'maritime_build_tiles':int(water.sum()),'harbour_curves':len(ports),
           'river_slot_candidates':13,'mountain_slot_candidates':10,'live_game_tested':False,
           'river_paths':2,'terrain_peak_m':float(h.max()),'meshes':mesh_count,'height_pages':page_count,
           'river_tiles':int(river.sum()),'ford_tiles':int(ford.sum()),'flagship_spawn_local':spawn}
    (OUT/'Pruefbericht.json').write_text(json.dumps(stats,indent=2)+'\n',encoding='utf-8')
    np.savez_compressed(WORK/'sinus-cape-height.npz',height=np.rint(h*128).astype('<i2'),build=build,area=area)
    print(json.dumps(stats),flush=True)


if __name__=='__main__':
    main()
