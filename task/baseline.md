# profile

tree /root/gpufree-data/Faster-CoTracker3/targets/reference, config None

5 iterations after warmup of 10; instrumented (not comparable with `time`)

window 4.96 s for 5 iterations; GPU busy 3.81 s (77%); kernel time 3.81 s (rank 0)

host time per iteration (s): 1.021, 0.99, 0.984, 0.984, 0.985

## kernel time by category (ms, rank 0)

| category | ms |
|---|---|
| memcpy/cast | 983.6 |
| grid_sample | 912.8 |
| gemm | 647.9 |
| elementwise/reduce | 400.6 |
| conv | 381.4 |
| norm | 191.7 |
| other | 115.1 |

## GPU time inside model calls (forward only)

| call | GPU ms | calls | CPU ms |
|---|---|---|---|
| CoTrackerThreeOffline | 2618.68 | 10 | 1316.84 |
| corr_mlp | 165.61 | 160 | 19.38 |
| fnet | 710.8 | 10 | 35.0 |
| updateformer | 680.61 | 40 | 299.45 |

## top kernels

| ms | calls | share | kernel |
|---|---|---|---|
| 773.364 | 100 | 0.2032 | `void at::native::(anonymous namespace)::grid_sampler_3d_backward_kernel<float, int>(int, at::cuda::detail::TensorInfo<float const, int>, at:` |
| 363.287 | 2495 | 0.0955 | `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase&):` |
| 173.476 | 4940 | 0.0456 | `void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase&)::{lambda()#3}::operator()() const:` |
| 139.484 | 100 | 0.0367 | `void at::native::(anonymous namespace)::grid_sampler_3d_kernel<float, int>(int, at::cuda::detail::TensorInfo<float const, int>, at::cuda::de` |
| 122.814 | 2790 | 0.0323 | `void at::native::vectorized_elementwise_kernel<4, at::native::bfloat16_copy_kernel_cuda(at::TensorIteratorBase&)::{lambda(float)#1}, std::ar` |
| 109.083 | 580 | 0.0287 | `void cudnn::engines_precompiled::nchwToNhwcKernel<__nv_bfloat16, __nv_bfloat16, float, false, true, (cudnnKernelDataType_t)0>(cudnn::engines` |
| 84.28 | 680 | 0.0221 | `Memcpy DtoD (Device -> Device)` |
| 76.144 | 80 | 0.02 | `void cutlass::Kernel2<cutlass_75_tensorop_bf16_s1688gemm_bf16_128x256_tn_align1>(cutlass_75_tensorop_bf16_s1688gemm_bf16_128x256_tn_align1::` |
| 70.79 | 80 | 0.0186 | `void cutlass::Kernel2<cutlass_75_tensorop_bf16_s1688gemm_bf16_256x128_nn_align1>(cutlass_75_tensorop_bf16_s1688gemm_bf16_256x128_nn_align1::` |
| 68.172 | 80 | 0.0179 | `void cutlass::Kernel2<cutlass_75_tensorop_bf16_s1688gemm_bf16_128x64_nn_align1>(cutlass_75_tensorop_bf16_s1688gemm_bf16_128x64_nn_align1::Pa` |
| 67.283 | 105 | 0.0177 | `void at::native::batch_norm_backward_kernel<c10::BFloat16, c10::BFloat16, float, int>(at::GenericPackedTensorAccessor<c10::BFloat16 const, 3` |
| 60.868 | 80 | 0.016 | `void cutlass::Kernel2<cutlass_75_tensorop_bf16_s1688gemm_bf16_256x128_nt_align1>(cutlass_75_tensorop_bf16_s1688gemm_bf16_256x128_nt_align1::` |
| 57.559 | 80 | 0.0151 | `void cutlass::Kernel2<cutlass_75_tensorop_bf16_s1688gemm_bf16_64x64_nn_align1>(cutlass_75_tensorop_bf16_s1688gemm_bf16_64x64_nn_align1::Para` |
| 54.511 | 1380 | 0.0143 | `void at::native::reduce_kernel<128, 4, at::native::ReduceOp<c10::BFloat16, at::native::func_wrapper_t<c10::BFloat16, at::native::sum_functor` |
| 51.911 | 15 | 0.0136 | `void at::native::(anonymous namespace)::upsample_bilinear2d_out_frame<float, float>(int, float, float, bool, at::GenericPackedTensorAccessor` |
| 50.394 | 565 | 0.0132 | `ampere_bf16_s16816gemm_bf16_128x128_ldg8_f2f_stages_32x5_nn` |
| 49.426 | 480 | 0.013 | `ampere_bf16_s16816gemm_bf16_128x128_ldg8_relu_f2f_stages_32x5_tn` |
| 45.894 | 50 | 0.0121 | `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_bf16_s16816dgrad_optimized_bf16_128x128_32x4_nhwc_unity_stride_align8>(cutlass_tensorop_bf16` |
| 44.86 | 170 | 0.0118 | `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native::CUDAFunctor_add<c10::BFloat16> >(at::TensorIterat` |
| 44.499 | 680 | 0.0117 | `ampere_bf16_s16816gemm_bf16_128x128_ldg8_f2f_stages_64x3_nt` |
| 43.791 | 285 | 0.0115 | `void cudnn::engines_precompiled::nhwcToNchwKernel<__nv_bfloat16, __nv_bfloat16, float, true, false, (cudnnKernelDataType_t)0>(cudnn::engines` |
| 39.393 | 955 | 0.0104 | `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<float>, std::array<char*, 3ul> >(int, at::native::CUDAFunctor_` |
| 38.485 | 755 | 0.0101 | `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase&):` |
| 35.763 | 130 | 0.0094 | `void at::native::vectorized_elementwise_kernel<4, at::native::BinaryFunctor<c10::BFloat16, c10::BFloat16, c10::BFloat16, at::native::(anonym` |
| 34.504 | 2330 | 0.0091 | `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<c10::BFloat16>, std::array<char*, 3ul> >(int, at::native::CUDA` |
| 33.894 | 80 | 0.0089 | `void cutlass::Kernel2<cutlass_75_tensorop_bf16_s1688gemm_bf16_64x128_nt_align1>(cutlass_75_tensorop_bf16_s1688gemm_bf16_64x128_nt_align1::Pa` |
| 33.279 | 600 | 0.0087 | `void at::native::(anonymous namespace)::vectorized_layer_norm_kernel<float, float>(int, float, float const*, float const*, float const*, flo` |
| 33.159 | 630 | 0.0087 | `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::native::CUDAFunctor_add<float> >(at::TensorIteratorBase&,` |
| 31.152 | 15 | 0.0082 | `void at::native::(anonymous namespace)::upsample_bilinear2d_backward_out_frame<float, float>(unsigned long, int, int, int, int, float, float` |
| 30.651 | 600 | 0.0081 | `void at::native::(anonymous namespace)::layer_norm_grad_input_kernel_vectorized<float, float>(float const*, float const*, float const*, floa` |
| 30.385 | 105 | 0.008 | `void at::native::batch_norm_transform_input_kernel<c10::BFloat16, c10::BFloat16, float, true, int>(at::GenericPackedTensorAccessor<c10::BFlo` |
| 30.056 | 105 | 0.0079 | `void at::native::batch_norm_collect_statistics_kernel<at::native::Var, c10::BFloat16, c10::BFloat16, float, int>(at::GenericPackedTensorAcce` |
| 30.015 | 5 | 0.0079 | `_ZN17cutlass__5x_cudnn6KernelINS_4conv6kernel23ImplicitGemmConvolutionINS1_11threadblock22ImplicitGemmMultistageINS_4gemm9GemmShapeILi256ELi` |
| 27.757 | 20 | 0.0073 | `sm80_xmma_wgrad_implicit_gemm_indexed_bf16bf16_bf16f32_f32_nhwckrsc_nhwc_tilesize64x128x32_stage5_warpsize2x2x1_g1_tensor16x8x16_execute_ker` |
| 27.455 | 320 | 0.0072 | `ampere_bf16_s16816gemm_bf16_128x256_ldg8_relu_f2f_stages_64x3_tn` |
| 27.153 | 10 | 0.0071 | `Memcpy HtoD (Pinned -> Device)` |
| 25.826 | 10 | 0.0068 | `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_bf16_s16816fprop_optimized_bf16_128x128_32x3_nhwc_align8>(cutlass_tensorop_bf16_s16816fprop_` |
| 24.385 | 405 | 0.0064 | `void at::native::vectorized_elementwise_kernel<4, at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<flo` |
| 23.982 | 130 | 0.0063 | `void at::native::vectorized_elementwise_kernel<4, at::native::(anonymous namespace)::launch_clamp_scalar(at::TensorIteratorBase&, c10::Scala` |
| 23.902 | 25 | 0.0063 | `sm80_xmma_dgrad_implicit_gemm_bf16bf16_bf16f32_f32_nhwckrsc_nhwc_tilesize256x64x32_stage3_warpsize4x1x1_g1_tensor16x8x16_execute_kernel__5x_` |

## top CPU ops (self time)

| ms | calls | op |
|---|---|---|
| 101.85 | 7780 | aten::index |
| 100.35 | 19635 | aten::copy_ |
| 72.39 | 2565 | aten::nonzero |
| 53.55 | 25725 | aten::select |
| 51.06 | 12150 | aten::empty_strided |
| 48.43 | 2900 | aten::mm |
| 40.67 | 11475 | aten::empty |
| 36.66 | 1360 | aten::addmm |
| 35.9 | 10685 | aten::_to_copy |
| 35.0 | 22345 | aten::view |
| 34.98 | 57995 | aten::as_strided |
| 34.36 | 1680 | aten::bmm |
| 31.64 | 9570 | aten::_local_scalar_dense |
| 25.9 | 2565 | aten::eq |
| 25.35 | 1660 | aten::sum |
| 23.8 | 18070 | aten::reshape |
| 17.59 | 3855 | aten::add_ |
| 17.05 | 1715 | aten::add |
| 17.01 | 11745 | aten::transpose |
| 16.0 | 9665 | aten::t |
| 13.36 | 1350 | aten::mul |
| 13.19 | 11870 | aten::to |
| 12.61 | 4705 | aten::slice |
| 10.86 | 2560 | aten::random_ |
| 10.17 | 2330 | aten::linear |

---

# Kernel utilization (timing_profile.trace.json)

- device 0 (NVIDIA A100-SXM4-80GB), SMs: 108, peak bandwidth used for ratios: 2.04 TB/s
- window 4928.560 ms, 54120 kernels (11 per ms), 181 kernel classes, 1 streams
- GPU busy (union of kernels): 3653.098 ms = 74.1% of the window; sum of kernel durations 3653.099 ms
- kernel time in `short` classes: 295.125 ms (8.1%), 30940 launches
- kernel time in `under-filled` classes: 308.470 ms (8.4%), 27230 launches
- kernel time in `tail` classes: 7.152 ms (0.2%), 80 launches
- kernel time in `skewed` classes: 1079.821 ms (29.6%), 17080 launches

## Kernel classes (by total time)

| kernel | calls | total ms | % | median us | p90 us | blocks | SM cov | waves | regs | smem KB | GB/s | % peak BW | flags |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `void at::native::(anonymous namespace)::grid_sampler_3d_backward_kernel<float, int>(int, at::...` | 100 | 773.364 | 21.2 | 9157.2 | 10503.9 | 5880 | 0.98 | 54.44 | 60 | 0.0 |  |  |  |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native::di...` | 2495 | 363.287 | 9.9 | 57.5 | 320.1 | 23040 | 0.99 | 213.33 | 16 | 0.0 |  |  | skewed |
| `void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIt...` | 4940 | 173.476 | 4.7 | 2.0 | 69.9 | 1 | 0.39 | 0.01 | 32 | 0.0 |  |  | short under-filled skewed |
| `void at::native::(anonymous namespace)::grid_sampler_3d_kernel<float, int>(int, at::cuda::det...` | 100 | 139.484 | 3.8 | 1556.6 | 2005.2 | 2940 | 0.89 | 27.22 | 57 | 0.0 |  |  |  |
| `void at::native::vectorized_elementwise_kernel<4, at::native::bfloat16_copy_kernel_cuda(at::T...` | 2790 | 122.814 | 3.4 | 5.2 | 58.9 | 1440 | 0.81 | 13.33 | 20 | 0.0 |  |  | skewed |
| `void cudnn::engines_precompiled::nchwToNhwcKernel<__nv_bfloat16, __nv_bfloat16, float, false,...` | 580 | 109.083 | 3.0 | 64.0 | 617.9 | 23040 | 1.00 | 213.33 | 32 | 2.1 |  |  | skewed |
| `void cutlass::Kernel2<cutlass_75_tensorop_bf16_s1688gemm_bf16_128x256_tn_align1>(cutlass_75_t...` | 80 | 76.144 | 2.1 | 951.9 | 954.2 | 480 | 1.00 | 4.44 | 229 | 48.0 |  |  |  |
| `void cutlass::Kernel2<cutlass_75_tensorop_bf16_s1688gemm_bf16_256x128_nn_align1>(cutlass_75_t...` | 80 | 70.790 | 1.9 | 884.9 | 885.8 | 3840 | 1.00 | 35.56 | 229 | 48.0 |  |  |  |
| `void cutlass::Kernel2<cutlass_75_tensorop_bf16_s1688gemm_bf16_128x64_nn_align1>(cutlass_75_te...` | 80 | 68.172 | 1.9 | 852.2 | 852.9 | 23552 | 1.00 | 218.07 | 168 | 24.0 |  |  |  |
| `void at::native::batch_norm_backward_kernel<c10::BFloat16, c10::BFloat16, float, int>(at::Gen...` | 105 | 67.283 | 1.8 | 510.3 | 1674.8 | 7680 | 1.00 | 71.11 | 31 | 0.2 |  |  |  |
| `void cutlass::Kernel2<cutlass_75_tensorop_bf16_s1688gemm_bf16_256x128_nt_align1>(cutlass_75_t...` | 80 | 60.868 | 1.7 | 760.8 | 762.2 | 864 | 1.00 | 8.00 | 226 | 48.0 |  |  |  |
| `void cutlass::Kernel2<cutlass_75_tensorop_bf16_s1688gemm_bf16_64x64_nn_align1>(cutlass_75_ten...` | 80 | 57.559 | 1.6 | 719.5 | 720.0 | 23552 | 1.00 | 218.07 | 128 | 16.0 |  |  |  |
| `void at::native::reduce_kernel<128, 4, at::native::ReduceOp<c10::BFloat16, at::native::func_w...` | 1380 | 54.511 | 1.5 | 50.3 | 64.2 | 1440 | 1.00 | 13.33 | 47 | 2.0 |  |  |  |
| `void at::native::(anonymous namespace)::upsample_bilinear2d_out_frame<float, float>(int, floa...` | 15 | 51.911 | 1.4 | 3584.1 | 4155.3 | 12 | 0.11 | 0.11 | 52 | 0.0 |  |  | under-filled |
| `ampere_bf16_s16816gemm_bf16_128x128_ldg8_f2f_stages_32x5_nn` | 565 | 50.394 | 1.4 | 56.7 | 186.0 | 810 | 1.00 | 7.50 | 222 | 80.0 |  |  |  |
| `ampere_bf16_s16816gemm_bf16_128x128_ldg8_relu_f2f_stages_32x5_tn` | 480 | 49.426 | 1.4 | 81.9 | 203.4 | 1125 | 1.00 | 10.42 | 226 | 80.0 |  |  |  |
| `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_bf16_s16816dgrad_optimized_bf16_128x128_32x4_...` | 50 | 45.894 | 1.3 | 230.5 | 679.5 | 1440 | 1.00 | 13.33 | 243 | 64.0 |  |  | skewed |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native::CU...` | 170 | 44.860 | 1.2 | 89.7 | 957.4 | 34560 | 1.00 | 320.00 | 16 | 0.0 |  |  | skewed |
| `ampere_bf16_s16816gemm_bf16_128x128_ldg8_f2f_stages_64x3_nt` | 680 | 44.499 | 1.2 | 55.3 | 136.2 | 90 | 0.91 | 0.83 | 230 | 96.0 |  |  |  |
| `void cudnn::engines_precompiled::nhwcToNchwKernel<__nv_bfloat16, __nv_bfloat16, float, true, ...` | 285 | 43.791 | 1.2 | 61.2 | 478.8 | 23040 | 1.00 | 213.33 | 32 | 2.1 |  |  | skewed |
| `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<float>, std::ar...` | 955 | 39.393 | 1.1 | 7.9 | 93.2 | 1440 | 0.66 | 13.33 | 32 | 0.0 |  |  | skewed |
| `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::native::di...` | 755 | 38.485 | 1.1 | 62.8 | 74.5 | 46080 | 0.97 | 426.67 | 16 | 0.0 |  |  |  |
| `void at::native::vectorized_elementwise_kernel<4, at::native::BinaryFunctor<c10::BFloat16, c1...` | 130 | 35.763 | 1.0 | 240.4 | 635.6 | 69120 | 1.00 | 640.00 | 30 | 0.0 |  |  |  |
| `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<c10::BFloat16>,...` | 2330 | 34.504 | 0.9 | 2.7 | 4.0 | 96 | 0.52 | 0.89 | 30 | 0.0 |  |  | short skewed |
| `void cutlass::Kernel2<cutlass_75_tensorop_bf16_s1688gemm_bf16_64x128_nt_align1>(cutlass_75_te...` | 80 | 33.894 | 0.9 | 423.6 | 425.4 | 512 | 1.00 | 4.74 | 157 | 24.0 |  |  |  |
| `void at::native::(anonymous namespace)::vectorized_layer_norm_kernel<float, float>(int, float...` | 600 | 33.279 | 0.9 | 53.7 | 102.9 | 17280 | 1.00 | 160.00 | 32 | 0.0 |  |  |  |
| `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::native::CU...` | 630 | 33.159 | 0.9 | 19.5 | 103.2 | 17640 | 1.00 | 163.33 | 16 | 0.0 |  |  | skewed |
| `void at::native::(anonymous namespace)::upsample_bilinear2d_backward_out_frame<float, float>(...` | 15 | 31.152 | 0.9 | 1633.0 | 3329.6 | 92160 | 1.00 | 853.33 | 30 | 0.0 |  |  |  |
| `void at::native::(anonymous namespace)::layer_norm_grad_input_kernel_vectorized<float, float>...` | 600 | 30.651 | 0.8 | 49.5 | 98.7 | 17280 | 1.00 | 160.00 | 32 | 0.0 |  |  |  |
| `void at::native::batch_norm_transform_input_kernel<c10::BFloat16, c10::BFloat16, float, true,...` | 105 | 30.385 | 0.8 | 256.9 | 708.7 | 7680 | 1.00 | 71.11 | 23 | 0.0 |  |  |  |
| `void at::native::batch_norm_collect_statistics_kernel<at::native::Var, c10::BFloat16, c10::BF...` | 105 | 30.056 | 0.8 | 254.6 | 601.9 | 7680 | 1.00 | 71.11 | 28 | 0.6 |  |  |  |
| `_ZN17cutlass__5x_cudnn6KernelINS_4conv6kernel23ImplicitGemmConvolutionINS1_11threadblock22Imp...` | 5 | 30.015 | 0.8 | 6003.2 | 6005.1 | 96 | 0.89 | 0.89 | 231 | 72.0 |  |  |  |
| `sm80_xmma_wgrad_implicit_gemm_indexed_bf16bf16_bf16f32_f32_nhwckrsc_nhwc_tilesize64x128x32_st...` | 20 | 27.757 | 0.8 | 1392.5 | 1393.4 | 215 | 1.00 | 1.99 | 167 | 60.0 |  |  |  |
| `ampere_bf16_s16816gemm_bf16_128x256_ldg8_relu_f2f_stages_64x3_tn` | 320 | 27.455 | 0.8 | 51.9 | 176.4 | 240 | 0.94 | 2.22 | 238 | 144.0 |  |  |  |
| `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_bf16_s16816fprop_optimized_bf16_128x128_32x3_...` | 10 | 25.826 | 0.7 | 2581.5 | 4961.5 | 6480 | 1.00 | 60.00 | 230 | 48.0 |  |  |  |
| `void at::native::vectorized_elementwise_kernel<4, at::native::BinaryFunctor<float, float, flo...` | 405 | 24.385 | 0.7 | 11.2 | 116.2 | 1920 | 0.74 | 17.78 | 32 | 0.0 |  |  | skewed |
| `void at::native::vectorized_elementwise_kernel<4, at::native::(anonymous namespace)::launch_c...` | 130 | 23.982 | 0.7 | 154.0 | 433.7 | 69120 | 1.00 | 640.00 | 30 | 0.0 |  |  |  |
| `sm80_xmma_dgrad_implicit_gemm_bf16bf16_bf16f32_f32_nhwckrsc_nhwc_tilesize256x64x32_stage3_war...` | 25 | 23.902 | 0.7 | 1091.0 | 1097.6 | 11520 | 1.00 | 106.67 | 254 | 60.0 |  |  |  |
| `void at::native::vectorized_elementwise_kernel<4, at::native::GeluBackwardCUDAKernelImpl(at::...` | 240 | 22.938 | 0.6 | 89.8 | 177.4 | 25920 | 1.00 | 240.00 | 32 | 0.0 |  |  |  |
| `sm80_xmma_fprop_implicit_gemm_bf16bf16_bf16f32_f32_nhwckrsc_nhwc_tilesize256x64x32_stage3_war...` | 25 | 22.289 | 0.6 | 1061.5 | 1066.0 | 11520 | 1.00 | 106.67 | 254 | 60.0 |  |  |  |

## Repeated kernel chains (fusion candidates)

Back-to-back kernels on one stream (each shorter than 20 us, gaps at most 10 us) that recur as the same sequence. `span` runs from the first kernel's start to the last kernel's end; `gap share` is the part of the span between kernels (negative: the members overlap in time, e.g. programmatic dependent launch); `SM cov` is the mean grid coverage of the members; `flagged` counts members in short or under-filled classes.

| # | stream | kernels | occurrences | span us | kernel us | gap share | SM cov | flagged | total ms | % of kernel time | members |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 7 | 4 | 234 | 50.4 | 41.9 | 17% | 0.92 | 1/4 | 11.798 | 0.3 | `ampere_bf16_s16816gemm_bf16_128x64_ld...` -> `ampere_bf16_s16816gemm_bf16_128x64_ld...` -> `void cublasLt::splitKreduce_kernel<32...` -> `void at::native::reduce_kernel<128, 4...` |
| 2 | 7 | 16 | 55 | 204.5 | 183.7 | 10% | 0.92 | 2/16 | 11.249 | 0.3 | `void at::native::elementwise_kernel<1...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` -> `void (anonymous namespace)::softmax_w...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `void at::native::elementwise_kernel<1...` -> `void at::native::(anonymous namespace...` -> `ampere_bf16_s16816gemm_bf16_128x128_l...` -> `ampere_bf16_s16816gemm_bf16_128x128_l...` -> `void cublasLt::splitKreduce_kernel<32...` -> `void at::native::reduce_kernel<128, 4...` |
| 3 | 7 | 4 | 330 | 31.7 | 28.6 | 10% | 0.61 | 3/4 | 10.452 | 0.3 | `void at::native::reduce_kernel<128, 4...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::unrolled_elementwise...` |
| 4 | 7 | 16 | 44 | 191.5 | 175.8 | 8% | 0.91 | 1/16 | 8.428 | 0.2 | `ampere_bf16_s16816gemm_bf16_128x128_l...` -> `void at::native::vectorized_elementwi...` -> `ampere_bf16_s16816gemm_bf16_128x256_l...` -> `void at::native::elementwise_kernel<1...` -> `void at::native::elementwise_kernel<1...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `void at::native::vectorized_elementwi...` -> `void at::native::unrolled_elementwise...` -> `void (anonymous namespace)::softmax_w...` -> `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `void at::native::elementwise_kernel<1...` -> `ampere_bf16_s16816gemm_bf16_128x128_l...` -> `void at::native::unrolled_elementwise...` -> `void at::native::(anonymous namespace...` |
| 5 | 7 | 7 | 80 | 66.6 | 60.2 | 10% | 0.79 | 2/7 | 5.327 | 0.1 | `void at::native::unrolled_elementwise...` -> `void at::native::(anonymous namespace...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `ampere_bf16_s16816gemm_bf16_128x64_ld...` -> `ampere_bf16_s16816gemm_bf16_128x64_ld...` -> `void cublasLt::splitKreduce_kernel<32...` |
| 6 | 7 | 3 | 118 | 40.7 | 38.4 | 6% | 0.92 | 1/3 | 4.804 | 0.1 | `ampere_bf16_s16816gemm_bf16_128x128_l...` -> `ampere_bf16_s16816gemm_bf16_128x128_l...` -> `void cublasLt::splitKreduce_kernel<32...` |
| 7 | 7 | 3 | 120 | 33.8 | 31.8 | 6% | 0.94 | 0/3 | 4.059 | 0.1 | `void at::native::unrolled_elementwise...` -> `void at::native::(anonymous namespace...` -> `void at::native::vectorized_elementwi...` |
| 8 | 7 | 4 | 205 | 18.6 | 15.5 | 17% | 0.45 | 4/4 | 3.816 | 0.1 | `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` |
| 9 | 7 | 11 | 30 | 105.1 | 89.4 | 15% | 0.81 | 4/11 | 3.153 | 0.1 | `void at::native::unrolled_elementwise...` -> `void at::native::(anonymous namespace...` -> `void at::native::elementwise_kernel<1...` -> `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` -> `ampere_bf16_s16816gemm_bf16_128x64_ld...` -> `ampere_bf16_s16816gemm_bf16_128x64_ld...` -> `void cublasLt::splitKreduce_kernel<32...` -> `void at::native::reduce_kernel<128, 4...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` |
| 10 | 7 | 4 | 60 | 48.1 | 45.0 | 6% | 0.89 | 0/4 | 2.885 | 0.1 | `ampere_bf16_s16816gemm_bf16_128x128_l...` -> `void at::native::elementwise_kernel<1...` -> `void at::native::(anonymous namespace...` -> `void at::native::vectorized_elementwi...` |
| 11 | 7 | 16 | 15 | 179.6 | 164.0 | 9% | 0.91 | 1/16 | 2.694 | 0.1 | `ampere_bf16_s16816gemm_bf16_128x256_l...` -> `void at::native::elementwise_kernel<1...` -> `void at::native::elementwise_kernel<1...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `void at::native::vectorized_elementwi...` -> `void at::native::unrolled_elementwise...` -> `void (anonymous namespace)::softmax_w...` -> `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` -> `void cutlass::Kernel2<cutlass_80_wmma...` -> `void at::native::elementwise_kernel<1...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `ampere_bf16_s16816gemm_bf16_128x128_l...` -> `void at::native::unrolled_elementwise...` -> `void at::native::(anonymous namespace...` |
| 12 | 7 | 8 | 60 | 44.4 | 37.1 | 16% | 0.58 | 5/8 | 2.661 | 0.1 | `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::(anonymous namespace...` -> `void (anonymous namespace)::elementwi...` -> `void (anonymous namespace)::elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::(anonymous namespace...` -> `void at::native::elementwise_kernel<1...` |
| 13 | 7 | 3 | 74 | 33.7 | 31.6 | 6% | 0.79 | 1/3 | 2.491 | 0.1 | `void at::native::unrolled_elementwise...` -> `void at::native::elementwise_kernel<1...` -> `ampere_bf16_s16816gemm_bf16_128x64_ld...` |
| 14 | 7 | 12 | 15 | 116.2 | 104.7 | 10% | 0.89 | 0/12 | 1.743 | 0.0 | `void at::native::unrolled_elementwise...` -> `void at::native::(anonymous namespace...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `ampere_bf16_s16816gemm_bf16_128x128_l...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `ampere_bf16_s16816gemm_bf16_128x256_l...` -> `void at::native::elementwise_kernel<1...` -> `void at::native::elementwise_kernel<1...` |
| 15 | 7 | 16 | 15 | 93.8 | 71.7 | 24% | 0.64 | 9/16 | 1.407 | 0.0 | `void at::native::elementwise_kernel<1...` -> `void at::native::(anonymous namespace...` -> `void at::native::elementwise_kernel<1...` -> `void at::native::elementwise_kernel<1...` -> `void at::native::elementwise_kernel<1...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::(anonymous namespace...` -> `void (anonymous namespace)::elementwi...` -> `void (anonymous namespace)::elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::(anonymous namespace...` -> `void at::native::elementwise_kernel<1...` |
| 16 | 7 | 4 | 45 | 30.5 | 27.3 | 10% | 0.82 | 0/4 | 1.372 | 0.0 | `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` -> `void at::native::(anonymous namespace...` |
| 17 | 7 | 3 | 40 | 33.2 | 31.2 | 6% | 0.88 | 0/3 | 1.330 | 0.0 | `void at::native::elementwise_kernel<1...` -> `void at::native::(anonymous namespace...` -> `void at::native::vectorized_elementwi...` |
| 18 | 7 | 3 | 60 | 22.1 | 20.0 | 10% | 0.59 | 2/3 | 1.325 | 0.0 | `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::(anonymous namespace...` |
| 19 | 7 | 3 | 105 | 12.6 | 10.4 | 17% | 0.81 | 0/3 | 1.318 | 0.0 | `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` |
| 20 | 7 | 5 | 30 | 43.5 | 39.5 | 9% | 0.71 | 1/5 | 1.305 | 0.0 | `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` -> `void at::native::(anonymous namespace...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` |
| 21 | 7 | 16 | 16 | 66.8 | 48.1 | 28% | 0.51 | 11/16 | 1.069 | 0.0 | `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::reduce_kernel<512, 1...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::reduce_kernel<512, 1...` -> `void at::native::reduce_kernel<512, 1...` |
| 22 | 7 | 3 | 60 | 17.7 | 15.6 | 12% | 0.68 | 2/3 | 1.061 | 0.0 | `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` |
| 23 | 7 | 16 | 15 | 65.7 | 50.1 | 24% | 0.74 | 4/16 | 0.986 | 0.0 | `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` -> `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` -> `void at::native::vectorized_elementwi...` -> `void at::native::reduce_kernel<256, 2...` |
| 24 | 7 | 6 | 15 | 60.9 | 55.6 | 9% | 0.89 | 0/6 | 0.913 | 0.0 | `void at::native::elementwise_kernel<1...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `ampere_bf16_s16816gemm_bf16_128x128_l...` -> `void at::native::elementwise_kernel<1...` -> `void at::native::(anonymous namespace...` |
| 25 | 7 | 10 | 10 | 86.8 | 72.4 | 17% | 0.79 | 4/10 | 0.868 | 0.0 | `void cublasLt::splitKreduce_kernel<32...` -> `void at::native::reduce_kernel<128, 4...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` -> `void at::native::(anonymous namespace...` -> `void at::native::elementwise_kernel<1...` -> `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` |
| 26 | 7 | 3 | 15 | 55.2 | 52.9 | 4% | 1.00 | 0/3 | 0.827 | 0.0 | `void cudnn::engines_precompiled::nhwc...` -> `void cudnn::engines_precompiled::nchw...` -> `void cudnn::engines_precompiled::nchw...` |
| 27 | 7 | 3 | 30 | 26.9 | 24.9 | 8% | 0.88 | 0/3 | 0.808 | 0.0 | `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` |
| 28 | 7 | 3 | 45 | 17.5 | 15.4 | 12% | 0.78 | 0/3 | 0.785 | 0.0 | `void at::native::elementwise_kernel<1...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` |
| 29 | 7 | 3 | 20 | 35.4 | 33.4 | 6% | 0.99 | 0/3 | 0.709 | 0.0 | `void at::native::elementwise_kernel<1...` -> `void at::native::(anonymous namespace...` -> `void at::native::elementwise_kernel<1...` |
| 30 | 7 | 12 | 5 | 141.3 | 124.4 | 12% | 0.90 | 2/12 | 0.707 | 0.0 | `void at::native::reduce_kernel<128, 4...` -> `void at::native::unrolled_elementwise...` -> `void at::native::(anonymous namespace...` -> `void at::native::elementwise_kernel<1...` -> `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` -> `ampere_bf16_s16816gemm_bf16_128x64_ld...` -> `ampere_bf16_s16816gemm_bf16_128x64_ld...` -> `void cublasLt::splitKreduce_kernel<32...` -> `void at::native::reduce_kernel<128, 4...` -> `void at::native::elementwise_kernel<1...` -> `void cutlass::Kernel2<cutlass_80_wmma...` |
| 31 | 7 | 8 | 15 | 45.1 | 37.8 | 16% | 0.67 | 4/8 | 0.677 | 0.0 | `void at::native::elementwise_kernel<1...` -> `void at::native::vectorized_elementwi...` -> `void at::native::(anonymous namespace...` -> `void (anonymous namespace)::elementwi...` -> `void (anonymous namespace)::elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::(anonymous namespace...` -> `void at::native::elementwise_kernel<1...` |
| 32 | 7 | 3 | 30 | 19.8 | 17.8 | 10% | 0.82 | 0/3 | 0.595 | 0.0 | `ampere_bf16_s16816gemm_bf16_128x128_l...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` |
| 33 | 7 | 5 | 15 | 36.5 | 32.4 | 11% | 0.93 | 0/5 | 0.548 | 0.0 | `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void cudnn::engines_precompiled::nchw...` -> `void cudnn::engines_precompiled::nchw...` |
| 34 | 7 | 3 | 15 | 33.3 | 31.2 | 6% | 0.69 | 1/3 | 0.500 | 0.0 | `void at::native::vectorized_elementwi...` -> `void at::native::batch_norm_transform...` -> `void at::native::vectorized_elementwi...` |
| 35 | 7 | 3 | 8 | 56.2 | 40.7 | 28% | 1.00 | 0/3 | 0.450 | 0.0 | `void at::native::(anonymous namespace...` -> `void at::native::vectorized_elementwi...` -> `void at::native::(anonymous namespace...` |
| 36 | 7 | 8 | 5 | 85.9 | 56.5 | 34% | 0.06 | 8/8 | 0.430 | 0.0 | `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` -> `void at_cuda_detail::cub::DeviceRadix...` |
| 37 | 7 | 6 | 16 | 26.0 | 20.9 | 20% | 0.35 | 5/6 | 0.417 | 0.0 | `void at::native::vectorized_elementwi...` -> `void at::native::reduce_kernel<512, 1...` -> `void at::native::reduce_kernel<512, 1...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` |
| 38 | 7 | 6 | 10 | 41.5 | 36.2 | 13% | 0.65 | 2/6 | 0.415 | 0.0 | `void at::native::vectorized_elementwi...` -> `void at::native::unrolled_elementwise...` -> `void at::native::unrolled_elementwise...` -> `void at::native::(anonymous namespace...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` |
| 39 | 7 | 8 | 14 | 29.0 | 21.6 | 25% | 0.55 | 4/8 | 0.405 | 0.0 | `void at::native::vectorized_elementwi...` -> `void at::native::elementwise_kernel<1...` -> `void at::native::elementwise_kernel<1...` -> `void (anonymous namespace)::elementwi...` -> `void (anonymous namespace)::elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::(anonymous namespace...` -> `void at::native::elementwise_kernel<1...` |
| 40 | 7 | 8 | 10 | 37.5 | 30.3 | 19% | 0.51 | 6/8 | 0.375 | 0.0 | `void at::native::elementwise_kernel<1...` -> `void at::native::vectorized_elementwi...` -> `void at::native::reduce_kernel<512, 1...` -> `void at::native::vectorized_elementwi...` -> `void at::native::unrolled_elementwise...` -> `void at::native::vectorized_elementwi...` -> `void at::native::vectorized_elementwi...` -> `void at::native::reduce_kernel<512, 1...` |

## Streams

| stream | kernels | busy ms | gaps ms | gaps > 1 us | median gap us |
|---:|---:|---:|---:|---:|---:|
| 7 | 54120 | 3653.099 | 1275.462 | 43843 | 2.2 |

Flags: `short` median < 5 us; `under-filled` grid covers < 50% of the SMs; `tail` 1-1.5 waves at one block per SM; `skewed` mean > 2x median (waiting inside the kernel, e.g. a collective on a lagging rank or a PDL wait; use the median); `bw-poor` < 30% of peak bandwidth (bytes model).
SM coverage and waves assume one resident block per SM; persistent kernels launch one grid per SM by design.
