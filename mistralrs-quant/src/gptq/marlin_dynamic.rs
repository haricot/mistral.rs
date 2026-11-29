//! Catalogue-driven Marlin admission and independent full-K stripes.
use candle_core::{DType,Device,Result,Tensor};
use candle_core::cuda::cudarc::driver::sys::CUdevice_attribute;
use crate::{dkr_cuda::catalog,typed_quant_launch as q};
use mistralrs_kernel_runtime::universal::MAX_TENSOR_BYTES;

const SHARED:u32=96*1024;
const MAX_PAR:usize=16;
#[derive(Clone,Copy,Debug)]
struct Tile{op:&'static str,awq:bool,mb:usize,tn:usize,tk:usize,g:i32,threads:u32}
const TILES:&[Tile]=&[
    Tile{op:"gptq_m1_n128_k128_gcol",awq:false,mb:1,tn:128,tk:128,g:-1,threads:256},
    Tile{op:"gptq_m1_n128_k128_g64",awq:false,mb:1,tn:128,tk:128,g:64,threads:256},
    Tile{op:"gptq_m1_n128_k128_g128",awq:false,mb:1,tn:128,tk:128,g:128,threads:256},
    Tile{op:"gptq_m1_n256_k64_gcol",awq:false,mb:1,tn:256,tk:64,g:-1,threads:256},
    Tile{op:"gptq_m1_n256_k64_g64",awq:false,mb:1,tn:256,tk:64,g:64,threads:256},
    Tile{op:"gptq_m1_n256_k64_g128",awq:false,mb:1,tn:256,tk:64,g:128,threads:256},
    Tile{op:"gptq_m2_n256_k64_gcol",awq:false,mb:2,tn:256,tk:64,g:-1,threads:256},
    Tile{op:"gptq_m2_n256_k64_g64",awq:false,mb:2,tn:256,tk:64,g:64,threads:256},
    Tile{op:"gptq_m2_n256_k64_g128",awq:false,mb:2,tn:256,tk:64,g:128,threads:256},
    Tile{op:"gptq_m3_n256_k64_gcol",awq:false,mb:3,tn:256,tk:64,g:-1,threads:256},
    Tile{op:"gptq_m3_n256_k64_g64",awq:false,mb:3,tn:256,tk:64,g:64,threads:256},
    Tile{op:"gptq_m3_n256_k64_g128",awq:false,mb:3,tn:256,tk:64,g:128,threads:256},
    Tile{op:"gptq_m1_n128_k64_gcol",awq:false,mb:1,tn:128,tk:64,g:-1,threads:128},
    Tile{op:"gptq_m1_n128_k64_g64",awq:false,mb:1,tn:128,tk:64,g:64,threads:128},
    Tile{op:"gptq_m1_n128_k64_g128",awq:false,mb:1,tn:128,tk:64,g:128,threads:128},
    Tile{op:"gptq_m2_n128_k64_gcol",awq:false,mb:2,tn:128,tk:64,g:-1,threads:128},
    Tile{op:"gptq_m2_n128_k64_g64",awq:false,mb:2,tn:128,tk:64,g:64,threads:128},
    Tile{op:"gptq_m2_n128_k64_g128",awq:false,mb:2,tn:128,tk:64,g:128,threads:128},
    Tile{op:"gptq_m3_n128_k64_gcol",awq:false,mb:3,tn:128,tk:64,g:-1,threads:128},
    Tile{op:"gptq_m3_n128_k64_g64",awq:false,mb:3,tn:128,tk:64,g:64,threads:128},
    Tile{op:"gptq_m3_n128_k64_g128",awq:false,mb:3,tn:128,tk:64,g:128,threads:128},
    Tile{op:"gptq_m4_n128_k64_gcol",awq:false,mb:4,tn:128,tk:64,g:-1,threads:128},
    Tile{op:"gptq_m4_n128_k64_g64",awq:false,mb:4,tn:128,tk:64,g:64,threads:128},
    Tile{op:"gptq_m4_n128_k64_g128",awq:false,mb:4,tn:128,tk:64,g:128,threads:128},
    Tile{op:"gptq_m1_n64_k128_gcol",awq:false,mb:1,tn:64,tk:128,g:-1,threads:128},
    Tile{op:"gptq_m1_n64_k128_g64",awq:false,mb:1,tn:64,tk:128,g:64,threads:128},
    Tile{op:"gptq_m1_n64_k128_g128",awq:false,mb:1,tn:64,tk:128,g:128,threads:128},
    Tile{op:"gptq_m2_n64_k128_gcol",awq:false,mb:2,tn:64,tk:128,g:-1,threads:128},
    Tile{op:"gptq_m2_n64_k128_g64",awq:false,mb:2,tn:64,tk:128,g:64,threads:128},
    Tile{op:"gptq_m2_n64_k128_g128",awq:false,mb:2,tn:64,tk:128,g:128,threads:128},
    Tile{op:"gptq_m3_n64_k128_gcol",awq:false,mb:3,tn:64,tk:128,g:-1,threads:128},
    Tile{op:"gptq_m3_n64_k128_g64",awq:false,mb:3,tn:64,tk:128,g:64,threads:128},
    Tile{op:"gptq_m3_n64_k128_g128",awq:false,mb:3,tn:64,tk:128,g:128,threads:128},
    Tile{op:"awq_m1_n128_k128_gcol",awq:true,mb:1,tn:128,tk:128,g:-1,threads:256},
    Tile{op:"awq_m1_n128_k128_g64",awq:true,mb:1,tn:128,tk:128,g:64,threads:256},
    Tile{op:"awq_m1_n128_k128_g128",awq:true,mb:1,tn:128,tk:128,g:128,threads:256},
    Tile{op:"awq_m1_n256_k64_gcol",awq:true,mb:1,tn:256,tk:64,g:-1,threads:256},
    Tile{op:"awq_m1_n256_k64_g64",awq:true,mb:1,tn:256,tk:64,g:64,threads:256},
    Tile{op:"awq_m1_n256_k64_g128",awq:true,mb:1,tn:256,tk:64,g:128,threads:256},
    Tile{op:"awq_m2_n256_k64_gcol",awq:true,mb:2,tn:256,tk:64,g:-1,threads:256},
    Tile{op:"awq_m2_n256_k64_g64",awq:true,mb:2,tn:256,tk:64,g:64,threads:256},
    Tile{op:"awq_m2_n256_k64_g128",awq:true,mb:2,tn:256,tk:64,g:128,threads:256},
    Tile{op:"awq_m3_n256_k64_gcol",awq:true,mb:3,tn:256,tk:64,g:-1,threads:256},
    Tile{op:"awq_m3_n256_k64_g64",awq:true,mb:3,tn:256,tk:64,g:64,threads:256},
    Tile{op:"awq_m3_n256_k64_g128",awq:true,mb:3,tn:256,tk:64,g:128,threads:256},
    Tile{op:"awq_m1_n128_k64_gcol",awq:true,mb:1,tn:128,tk:64,g:-1,threads:128},
    Tile{op:"awq_m1_n128_k64_g64",awq:true,mb:1,tn:128,tk:64,g:64,threads:128},
    Tile{op:"awq_m1_n128_k64_g128",awq:true,mb:1,tn:128,tk:64,g:128,threads:128},
    Tile{op:"awq_m2_n128_k64_gcol",awq:true,mb:2,tn:128,tk:64,g:-1,threads:128},
    Tile{op:"awq_m2_n128_k64_g64",awq:true,mb:2,tn:128,tk:64,g:64,threads:128},
    Tile{op:"awq_m2_n128_k64_g128",awq:true,mb:2,tn:128,tk:64,g:128,threads:128},
    Tile{op:"awq_m3_n128_k64_gcol",awq:true,mb:3,tn:128,tk:64,g:-1,threads:128},
    Tile{op:"awq_m3_n128_k64_g64",awq:true,mb:3,tn:128,tk:64,g:64,threads:128},
    Tile{op:"awq_m3_n128_k64_g128",awq:true,mb:3,tn:128,tk:64,g:128,threads:128},
    Tile{op:"awq_m4_n128_k64_gcol",awq:true,mb:4,tn:128,tk:64,g:-1,threads:128},
    Tile{op:"awq_m4_n128_k64_g64",awq:true,mb:4,tn:128,tk:64,g:64,threads:128},
    Tile{op:"awq_m4_n128_k64_g128",awq:true,mb:4,tn:128,tk:64,g:128,threads:128},
    Tile{op:"awq_m1_n64_k128_gcol",awq:true,mb:1,tn:64,tk:128,g:-1,threads:128},
    Tile{op:"awq_m1_n64_k128_g64",awq:true,mb:1,tn:64,tk:128,g:64,threads:128},
    Tile{op:"awq_m1_n64_k128_g128",awq:true,mb:1,tn:64,tk:128,g:128,threads:128},
    Tile{op:"awq_m2_n64_k128_gcol",awq:true,mb:2,tn:64,tk:128,g:-1,threads:128},
    Tile{op:"awq_m2_n64_k128_g64",awq:true,mb:2,tn:64,tk:128,g:64,threads:128},
    Tile{op:"awq_m2_n64_k128_g128",awq:true,mb:2,tn:64,tk:128,g:128,threads:128},
    Tile{op:"awq_m3_n64_k128_gcol",awq:true,mb:3,tn:64,tk:128,g:-1,threads:128},
    Tile{op:"awq_m3_n64_k128_g64",awq:true,mb:3,tn:64,tk:128,g:64,threads:128},
    Tile{op:"awq_m3_n64_k128_g128",awq:true,mb:3,tn:64,tk:128,g:128,threads:128},
];

#[derive(Debug)]
pub(super) struct Admission{
    k:usize,n:usize,groups:usize,dtype:DType,awq:bool,tiles:Vec<Tile>,
}
fn group_tag(k:usize,groups:usize)->Option<i32>{
    if k==0||groups==0||k%groups!=0{return None}
    if groups==1{return Some(-1)}
    match k/groups{64=>Some(64),128=>Some(128),_=>None}
}
fn profile_present(device:&Device,family:&str,op:&str,dt:DType)->Result<bool>{
    let tag=match dt{DType::F16=>"f16",DType::BF16=>"bf16",DType::I32=>"i32",_=>return Ok(false)};
    catalog()?.supports_operation_on_device(&format!("quant.{family}.{op}.{tag}.v1"),device).map_err(q::err)
}
pub(super) fn candidates(device:&Device,k:usize,n:usize,groups:usize,dt:DType,awq:bool)->Result<Option<Admission>>{
    if !device.is_cuda()||!matches!(dt,DType::F16|DType::BF16)||n==0||n%64!=0{return Ok(None)}
    let Some(g)=group_tag(k,groups) else{return Ok(None)};
    let stream=device.as_cuda_device()?.cuda_stream();let ctx=stream.context();
    ctx.bind_to_thread().map_err(q::err)?;
    // No compile-time architecture feature; a metadata absence is a normal
    // unsupported result. Check the actual manifest before asking for opt-in.
    let mut tiles=Vec::new();
    for &tile in TILES{
        if tile.awq==awq&&tile.g==g&&n%tile.tn==0&&k%tile.tk==0&&
            profile_present(device,"marlin",tile.op,dt)?{
            tiles.push(tile);
        }
    }
    if !tiles.iter().any(|t|t.mb==1){return Ok(None)}
    let limit=ctx.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN).map_err(q::err)?;
    if limit<SHARED as i32{return Ok(None)}
    q::dim(k)?;q::dim(n)?;q::dim(groups)?;
    q::dim(q::mul(k,n)?)?;
    Ok(Some(Admission{k,n,groups,dtype:dt,awq,tiles}))
}
pub(super) fn repack_available(device:&Device,awq:bool)->Result<bool>{
    profile_present(device,"marlin_repack",if awq{"awq4"}else{"gptq4"},DType::I32)
}

// GPTQ checkpoint zeros are stored as zero-minus-one. kU4B8 is fixed
// symmetric zero 8. Noncanonical act-order must stay on the SIMT path.
fn symmetric_canonical(z:&[i32],ids:&[i32],k:usize,n:usize,groups:usize)->bool{
    groups!=0&&k%groups==0&&ids.len()==k&&z.len()==groups*(n/8)&&
        z.iter().all(|&v|v as u32==0x77777777)&&
        ids.iter().enumerate().all(|(i,&g)|g>=0&&g as usize==i/(k/groups))
}
pub(super) fn raw_gptq_eligible(zeros:&Tensor,ids:&Tensor,k:usize,n:usize,groups:usize)->Result<bool>{
    q::check(zeros,zeros.device(),DType::I32,&[groups,n/8])?;
    q::check(ids,zeros.device(),DType::I32,&[k])?;
    let bytes=q::mul(q::mul(groups,n/8)?.checked_add(k).ok_or_else(||q::err("Marlin admission span overflow"))?,4)?;
    if bytes>MAX_TENSOR_BYTES{candle_core::bail!("Marlin admission budget")}
    let z=zeros.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<i32>()?;
    let ids=ids.to_device(&Device::Cpu)?.to_vec1::<i32>()?;
    Ok(symmetric_canonical(&z,&ids,k,n,groups))
}

// AWQ column interleave -> logical zero -> grouped scale permutation ->
// Marlin dequantizer interleave. Even for one group, zeros use 64-wide
// grouped permutation (scales themselves use the single-group permutation).
fn awq_words(words:&[i32],groups:usize,n:usize)->Result<Vec<i32>>{
    if n==0||n%64!=0||groups==0||words.len()!=q::mul(groups,n/8)?{
        candle_core::bail!("AWQ zero layout shape")
    }
    let undo=[0usize,4,1,5,2,6,3,7];
    let interleave=[0usize,2,4,6,1,3,5,7];
    let mut result=vec![0i32;words.len()];
    for g in 0..groups{for tile in 0..n/64{for w in 0..8{
        let mut packed=0u32;
        for (slot,&i) in interleave.iter().enumerate(){
            let pos=w*8+i;
            let col=tile*64+pos/8+8*(pos%8);
            let code=((words[g*(n/8)+col/8] as u32)>>(undo[col%8]*4))&15;
            packed|=code<<(slot*4);
        }
        result[g*(n/8)+tile*8+w]=packed as i32;
    }}}
    Ok(result)
}
pub(super) fn convert_awq_zeros(zeros:&Tensor,groups:usize,n:usize)->Result<Tensor>{
    q::check(zeros,zeros.device(),DType::I32,&[groups,n/8])?;
    if q::mul(q::mul(groups,n/8)?,8)? > MAX_TENSOR_BYTES{candle_core::bail!("AWQ zero conversion budget")}
    let words=zeros.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<i32>()?;
    Tensor::from_vec(awq_words(&words,groups,n)?,(groups,n/8),zeros.device())
}

fn choose(tiles:&[Tile],remaining:usize)->Result<(Tile,usize,usize)>{
    // Largest number of real rows, then smaller N tile for decode and
    // larger N tile for prefill. Never pad a multi-tile batch.
    let mut best:Option<(Tile,usize,usize)>=None;
    for &t in tiles{
        let cap=t.mb*16;
        let (m,par)=if remaining<=cap{
            if remaining.div_ceil(16)!=t.mb{continue}
            (remaining,1)
        }else{
            let par=(remaining/cap).min(MAX_PAR);
            (cap*par,par)
        };
        let better=best.is_none_or(|(old,old_m,_)|
            m>old_m||(m==old_m&&if remaining<=16{(t.tn,t.tk)<(old.tn,old.tk)}else{(t.tn,t.tk)>(old.tn,old.tk)}));
        if better{best=Some((t,m,par));}
    }
    best.ok_or_else(||q::err("Marlin no admitted M tile"))
}
fn independent_grid(k:usize,n:usize,groups:usize,t:Tile,m:usize,par:usize)->Result<[u32;3]>{
    if m==0||par==0||par>MAX_PAR||t.tk==0||t.tn==0||k%t.tk!=0||n%t.tn!=0||
        (par==1&&m.div_ceil(16)!=t.mb)||(par>1&&m!=16*t.mb*par){
        candle_core::bail!("Marlin invalid independent stripe geometry")
    }
    let kt=k/t.tk;let nt=n/t.tn;
    let group=group_tag(k,groups).ok_or_else(||q::err("Marlin group geometry"))?;
    if group!=t.g{candle_core::bail!("Marlin group/profile mismatch")}
    if group>0&&group as usize>=t.tk&&kt%(group as usize/t.tk)!=0{
        candle_core::bail!("Marlin stripe group rounding would change ownership")
    }
    let grid=q::mul(nt,par)?;
    // The device sets iters=ceil(kt*nt*par/grid), with group rounding.
    // Exactly kt iterations => one full K column per CTA, slice_count=1.
    q::dim(q::mul(kt,grid)?)?;
    for v in [q::mul(m,k)?,q::mul(m,n)?,q::mul(k,n)?,q::mul(groups,n)?]{q::dim(v)?;}
    Ok([q::dim(grid)?,1,1])
}
impl Admission{
    pub(super) fn admit(weight:&Tensor,scales:&Tensor,zeros:Option<&Tensor>,bits:i32,awq:bool)->Result<Self>{
        if bits!=4{candle_core::bail!("Marlin GEMM requires INT4")}
        let (wk,wn)=weight.dims2()?;
        let (groups,n)=scales.dims2()?;
        let k=q::mul(wk,16)?;
        if n==0||wn!=q::mul(n,2)?{candle_core::bail!("Marlin packed weight shape")}
        q::check(weight,weight.device(),DType::I32,&[wk,wn])?;
        q::check(scales,weight.device(),scales.dtype(),&[groups,n])?;
        match (awq,zeros){
            (true,Some(z))=>q::check(z,weight.device(),DType::I32,&[groups,n/8])?,
            (false,None)=>{},
            _=>candle_core::bail!("Marlin zero representation mismatch"),
        }
        candidates(weight.device(),k,n,groups,scales.dtype(),awq)?
            .ok_or_else(||q::err("Marlin exact catalog/geometry unavailable"))
    }
    pub(super) fn forward(&self,x:&Tensor,w:&Tensor,s:&Tensor,z:Option<&Tensor>)->Result<Tensor>{
        let (m,k)=x.dims2()?;
        if k!=self.k||s.dtype()!=self.dtype{candle_core::bail!("Marlin admission changed")}
        q::check(x,w.device(),self.dtype,&[m,k])?;
        q::check(w,w.device(),DType::I32,&[k/16,self.n*2])?;
        q::check(s,w.device(),self.dtype,&[self.groups,self.n])?;
        match (self.awq,z){
            (true,Some(z))=>q::check(z,w.device(),DType::I32,&[self.groups,self.n/8])?,
            (false,None)=>{},
            _=>candle_core::bail!("Marlin zero representation changed"),
        }
        if m==0{return Tensor::zeros((0,self.n),self.dtype,w.device())}
        let mut parts=Vec::new();let mut offset=0usize;
        while offset<m{
            let (tile,rows,par)=choose(&self.tiles,m-offset)?;
            let grid=independent_grid(k,self.n,self.groups,tile,rows,par)?;
            let a=x.narrow(0,offset,rows)?;
            let sr=if tile.g==-1{"marlin_scale_col_permuted.v1"}else{"marlin_scale_group_permuted.v1"};
            let mut inputs=vec![(&a,"activation",None),(w,"weight",Some("marlin_weight_int4_tile16x64_i32.v1")),
                (s,"scales",Some(sr))];
            if let Some(z)=z{inputs.push((z,"zeros",Some("marlin_awq_zero_int4_interleaved_i32.v1")))}
            // Keep private initialized locks to retain the historical ABI.
            // Full-K stripe ownership means the lock path is not reached.
            let outputs=[q::Output::zero_activation("output",self.dtype,q::mul(rows,self.n)?,None),
                q::Output::zero_u32("locks",grid[0] as usize,Some("marlin_stripe_locks_u32.v1"))];
            let scalars=[("m",q::dim(rows)?),("n",q::dim(self.n)?),("k",q::dim(k)?),("groups",q::dim(self.groups)?)];
            let mut out=q::from_tensors_with_shared("marlin",tile.op,self.dtype,w.device(),&inputs,&outputs,&scalars,grid,[tile.threads,1,1],SHARED)?;
            parts.push(q::tensor(out.remove(0),(rows,self.n)));
            offset+=rows;
        }
        if parts.len()==1{Ok(parts.remove(0))}else{Tensor::cat(&parts,0)}
    }
}

#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn independent_stripes_and_groups()->Result<()>{
        for awq in [false,true]{
            let tiles=TILES.iter().copied().filter(|t|t.awq==awq&&t.g==128&&512%t.tn==0&&512%t.tk==0).collect::<Vec<_>>();
            for m in 1..=2049{
                let mut left=m;
                while left>0{
                    let (t,r,p)=choose(&tiles,left)?;
                    let grid=independent_grid(512,512,4,t,r,p)?;
                    assert_eq!(grid[0] as usize,512/t.tn*p);
                    assert!(r<=left);left-=r;
                }
            }
        }
        assert!(symmetric_canonical(&[0x77777777;16],&(0..128).map(|i|i/64).collect::<Vec<i32>>(),128,64,2));
        assert!(!symmetric_canonical(&[0x77777776;16],&[0;128],128,64,2));
        Ok(())
    }
}
