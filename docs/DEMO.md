# Demonstration outline (about 5 minutes)

1. **Goal (30 s).** Show the formula in the README. Say why you chose it.
2. **Hardware (20 s).** Run `nvidia-smi`.
3. **Build (20 s).** `make clean && make`
4. **Correctness (40 s).**
   `./build/mini_attention --n 1024` and point at the PASS lines.
5. **Tiling (60 s).** Open `MatMulTiledKernel`. Explain the loads, both
   barriers and the shared memory loop. Run
   `./build/mini_attention --mode matmul --n 2048 --tile 32`.
6. **Streaming attention (90 s).** Explain online softmax with the two update
   equations, then one warp per query and the shuffle reduction.
7. **Large input (30 s).**
   `./build/mini_attention --mode attention --n 65536 --cpu-limit 0 --repeats 1`
   Report what happens to the materialized method on your GPU. Note that if it
   is skipped, this streaming result is not cross-checked.
8. **Heatmap (20 s).** Show both images and explain stripes and black triangle.
9. **Lessons and limits (30 s).** State one result that matched your prediction
   and one that did not.

Record your screen and voice, upload the video where the reviewer can open it,
and test the link in a private browser window.
