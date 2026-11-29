//! Typed Marlin tile repack, separate from the GEMM scheduler.
//! The caller supplies checkpoint-format packed words; all permutations are
//! validated and privately copied before submission.
use candle_core::{DType,Device,Result,Tensor};
use crate::typed_quant_launch as q;
use mistralrs_kernel_runtime::universal::MAX_TENSOR_BYTES;

fn validate_perm(values:&[u32],k:usize)->Result<()>{
    if values.len()!=k{candle_core::bail!("Marlin permutation length")}
    let mut seen=vec![false;k];
    for &v in values{
        let i=usize::try_from(v).map_err(q::err)?;
        if i>=k||seen[i]{candle_core::bail!("Marlin permutation is not a bijection")}
        seen[i]=true;
    }
    Ok(())
}
pub(super) fn repack(weight:&Tensor,perm:Option<&Tensor>,k:usize,bits:i32,awq:bool)->Result<Tensor>{
    if !matches!(bits,4|8)||!matches!(weight.dtype(),DType::I32|DType::U32)||k==0||k%16!=0{
        candle_core::bail!("Marlin repack bit width/storage/K tile mismatch")
    }
    if awq&&perm.is_some(){candle_core::bail!("AWQ repack does not accept a K permutation")}
    let pack=32/bits as usize;
    let (a,b)=weight.dims2()?;
    let n=if awq{q::mul(b,pack)?}else{b};
    if n==0||n%64!=0||a!=if awq{k}else{k/pack}{
        candle_core::bail!("Marlin repack checkpoint shape/N tile mismatch")
    }
    let count=q::mul(a,b)?;
    q::dim(k)?;q::dim(n)?;q::dim(count)?;
    // Bound the admission-time copy as well as both device spans.
    let index_bytes=if perm.is_some(){q::mul(k,4)?}else{0};
    let total=q::mul(count,8)?.checked_add(index_bytes).ok_or_else(||q::err("Marlin repack byte budget overflow"))?;
    if total>MAX_TENSOR_BYTES{candle_core::bail!("Marlin repack aggregate tensor budget")}
    let device=weight.device();
    q::check(weight,device,weight.dtype(),&[a,b])?;
    let permutation=if let Some(p)=perm{
        q::check(p,device,DType::U32,&[k])?;
        let values=p.to_device(&Device::Cpu)?.to_vec1::<u32>()?;
        validate_perm(&values,k)?;
        Some(Tensor::from_vec(values,k,device)?)
    }else{None};
    let has_perm=permutation.is_some();
    let (op,wr,or)=match (awq,bits,has_perm,weight.dtype()){
        (false,4,false,DType::I32)=>("gptq4","gptq_weight_4bit_i32.v1","marlin_weight_int4_tile16x64_i32.v1"),
        (false,4,false,DType::U32)=>("gptq4","gptq_weight_4bit_u32.v1","marlin_weight_int4_tile16x64_u32.v1"),
        (false,4,true,DType::I32)=>("gptq4_perm","gptq_weight_4bit_i32.v1","marlin_weight_int4_tile16x64_i32.v1"),
        (false,4,true,DType::U32)=>("gptq4_perm","gptq_weight_4bit_u32.v1","marlin_weight_int4_tile16x64_u32.v1"),
        (false,8,false,DType::I32)=>("gptq8","gptq_weight_8bit_i32.v1","marlin_weight_int8_tile16x64_i32.v1"),
        (false,8,false,DType::U32)=>("gptq8","gptq_weight_8bit_u32.v1","marlin_weight_int8_tile16x64_u32.v1"),
        (false,8,true,DType::I32)=>("gptq8_perm","gptq_weight_8bit_i32.v1","marlin_weight_int8_tile16x64_i32.v1"),
        (false,8,true,DType::U32)=>("gptq8_perm","gptq_weight_8bit_u32.v1","marlin_weight_int8_tile16x64_u32.v1"),
        (true,4,false,DType::I32)=>("awq4","awq_weight_4bit_i32.v1","marlin_weight_int4_tile16x64_i32.v1"),
        (true,4,false,DType::U32)=>("awq4","awq_weight_4bit_u32.v1","marlin_weight_int4_tile16x64_u32.v1"),
        (true,8,false,DType::I32)=>("awq8","awq_weight_8bit_i32.v1","marlin_weight_int8_tile16x64_i32.v1"),
        (true,8,false,DType::U32)=>("awq8","awq_weight_8bit_u32.v1","marlin_weight_int8_tile16x64_u32.v1"),
        _=>candle_core::bail!("Marlin repack unsupported profile"),
    };
    // Eight int4 pipeline stages, and a 16-element permutation when present.
    let shared=if awq{8*16*(64/pack/4)*16}
        else{8*(if has_perm{16}else{16/pack})*16*16+if has_perm{64}else{0}};
    let mut inputs=vec![(weight,"weight",Some(wr))];
    if let Some(p)=&permutation{inputs.push((p,"permutation",Some("marlin_k_permutation_u32.v1")))}
    let outputs=[q::Output::new("output",weight.dtype(),count,Some(or))];
    let scalars=[("k",q::dim(k)?),("n",q::dim(n)?)];
    // Exactly one K tile per CTA. No device ordinal or cross-CTA dependency.
    let grid=[q::dim(k/16)?,1,1];
    let mut out=q::from_tensors_with_shared("marlin_repack",op,weight.dtype(),device,
        &inputs,&outputs,&scalars,grid,[256,1,1],q::dim(shared)?)?;
    Ok(q::tensor(out.remove(0),(k/pack/2,q::mul(n,2)?)))
}

#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn typed_marlin_permutation_admission()->Result<()>{
        assert!(validate_perm(&[2,0,1],3).is_ok());
        assert!(validate_perm(&[2,0,0],3).is_err());
        assert!(validate_perm(&[2,0,3],3).is_err());
        assert!(validate_perm(&[2,0],3).is_err());
        Ok(())
    }
}
