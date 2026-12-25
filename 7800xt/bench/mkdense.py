import gguf,ctypes,numpy as np,re,sys,os
SRC='models/qwen4-35b-a3b/trunk40.gguf'; T=sys.argv[1]; OUT=sys.argv[2]
QT=getattr(gguf.GGMLQuantizationType,T)
g=ctypes.CDLL('/usr/lib/libggml-base.so')
q=g.ggml_quantize_chunk; q.restype=ctypes.c_size_t
q.argtypes=[ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int64,ctypes.c_int64,ctypes.c_int64,ctypes.c_void_p]
g.ggml_quantize_init.argtypes=[ctypes.c_int]; g.ggml_quantize_init(int(QT))
pat=re.compile(r'blk\.\d+\.(attn_qkv|attn_gate|ssm_out|attn_q|attn_output)\.weight$')
r=gguf.GGUFReader(SRC)
w=gguf.GGUFWriter(OUT,r.get_field('general.architecture').contents())
for f in r.fields.values():
    if f.name.startswith('GGUF.') or f.name in('general.architecture',) or f.name.startswith('tokenizer.') or f.name.startswith('split.'): continue
    vt=f.types[0]; st=f.types[-1] if vt==gguf.GGUFValueType.ARRAY else None
    w.add_key_value(f.name,f.contents(),vt,sub_type=st)
from concurrent.futures import ThreadPoolExecutor
E=[];b0=b1=0
def conv(t):
    x=gguf.quants.dequantize(t.data,t.tensor_type).astype(np.float32); nr,nc=x.shape
    bs,ts=gguf.GGML_QUANT_SIZES[QT]; o=np.empty((nr,nc//bs*ts),np.uint8)
    n=q(int(QT),x.ctypes.data,o.ctypes.data,0,nr,nc,None); assert n==o.nbytes
    y=gguf.quants.dequantize(o,QT); e=float(np.sqrt(((y-x)**2).sum()/(x**2).sum()))
    return t.name,o,e
ts=[t for t in r.tensors if '_exps.' not in t.name]
with ThreadPoolExecutor(6) as p: C={n:(o,e) for n,o,e in p.map(conv,[t for t in ts if pat.match(t.name) and t.tensor_type.name=='Q8_0'])}
for t in ts:
    if t.name in C: w.add_tensor(t.name,C[t.name][0],raw_dtype=QT); b0+=int(t.n_bytes);b1+=C[t.name][0].nbytes
    else: w.add_tensor(t.name,t.data,raw_dtype=t.tensor_type)
w.write_header_to_file();w.write_kv_data_to_file();w.write_tensors_to_file();w.close()
es=[e for _,e in C.values()]; print(T,'converted',len(C),'MiB %.0f -> %.0f'%(b0/2**20,b1/2**20),'relative error mean %.4f max %.4f'%(np.mean(es),max(es)),'file GiB %.2f'%(os.path.getsize(OUT)/2**30))
