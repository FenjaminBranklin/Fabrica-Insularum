"""Lossless Anno FileDB helpers, including zero-size attribute handling."""
from pathlib import Path
import sys,struct
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'island-feasibility'))
import filedb_io as db

def attributes(doc):
    stack=[]
    for i,(kind,tag,payload) in enumerate(doc.nodes):
        if kind=='open' and tag<32768:stack.append(doc.tags.get(tag,str(tag)))
        elif kind=='close':
            if stack:stack.pop()
        elif kind=='attr':yield i,doc.attrs.get(tag,str(tag)),payload,tuple(stack)

def end(doc,start):
    depth=0
    for i in range(start,len(doc.nodes)):
        kind,tag,_=doc.nodes[i]
        if kind=='open' and tag<32768:depth+=1
        elif kind=='close':
            depth-=1
            if depth==0:return i
    raise ValueError('Unclosed native element')

def element(doc,name):
    start=next(i for i,(k,t,b) in enumerate(doc.nodes) if k=='open' and doc.tags.get(t)==name)
    return start,end(doc,start)

def replace(doc,i,b):
    k,t,_=doc.nodes[i];doc.nodes[i]=('attr' if b else 'open',t,b)

def sparse_decode(doc,name,dtype='<u2'):
    lo,hi=element(doc,name);a=doc.attr_id
    dim={};blocks=[]
    for i in range(lo+1,hi):
        k,t,b=doc.nodes[i]
        if k=='attr' and doc.attrs.get(t) in ['x','y'] and not blocks:dim[doc.attrs[t]]=int.from_bytes(b,'little')
        if k=='open' and doc.tags.get(t)=='block':
            stop=end(doc,i);fields={doc.attrs.get(t,str(t)):b for k,t,b in doc.nodes[i+1:stop] if k=='attr'}
            blocks.append(fields)
    result=np.zeros((dim['y'],dim['x']),dtype=dtype)
    blockside=int.from_bytes(blocks[0]['x'],'little')
    for f in blocks[1:]:
        if f.get('mode')==b'\0':break
        x=int.from_bytes(f.get('x',b'\0'),'little');z=int.from_bytes(f.get('y',b'\0'),'little')
        value=int.from_bytes(f.get('default',b'\0'),'little')
        tile=np.frombuffer(f['values'],dtype=dtype).reshape(blockside,blockside) if 'values' in f else value
        result[z:z+blockside,x:x+blockside]=tile
    return result

def sparse_encode(doc,name,array,blockside=16):
    a=doc.attr_id;t=doc.tag_id;dt=array.dtype
    attr=lambda n,b:('attr',a(n),b)
    op=lambda n:('open',t(n),b'')
    cl=('close',0,b'')
    nodes=[op(name),attr('SparseEnabled',b'\1'),attr('x',struct.pack('<I',array.shape[1])),attr('y',struct.pack('<I',array.shape[0])),op('block'),attr('mode',b'\1'),attr('x',struct.pack('<H',blockside)),attr('y',struct.pack('<H',blockside)),attr('default',np.array(0,dtype=dt).tobytes()),cl]
    for z in range(0,array.shape[0],blockside):
        for x in range(0,array.shape[1],blockside):
            tile=array[z:z+blockside,x:x+blockside]
            nodes.extend([op('block'),attr('mode',b'\2')])
            if x:nodes.append(attr('x',struct.pack('<H',x)))
            if z:nodes.append(attr('y',struct.pack('<H',z)))
            if np.all(tile==tile.flat[0]):nodes.append(attr('default',tile.flat[:1].tobytes()))
            else:nodes.append(attr('values',tile.tobytes()))
            nodes.append(cl)
    nodes.extend([op('block'),attr('mode',b'\0'),cl,cl])
    lo,hi=element(doc,name);doc.nodes[lo:hi+1]=nodes

def sample(array,x,z):
    x,z=np.broadcast_arrays(np.clip(np.asarray(x)*2,0,512),np.clip(np.asarray(z)*2,0,512))
    ix=np.minimum(x.astype(int),511);iz=np.minimum(z.astype(int),511);fx=x-ix;fz=z-iz
    return array[iz,ix]*(1-fx)*(1-fz)+array[iz,ix+1]*fx*(1-fz)+array[iz+1,ix]*(1-fx)*fz+array[iz+1,ix+1]*fx*fz
