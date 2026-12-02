Set `BAREMETAL_TARGETS_IN_TITLE=1` to back single-level, single-sample,
uncompressed 2D colour targets with their own title memory instead of a host
copy (#500). Anything else keeps its copy.

Do not combine it with a pool-window experiment (views of large pools wrapped
as windows instead of whole pools). The target is made over the whole-pool
buffer, so a window over the same pages binds two no-copy buffers over one set
of pages in one pass. On an M1 Pro that crashed the driver every run (SIGBUS in
`AGX::ComputeContext::endComputePass`, frames 1650-1800). Whole-pool wraps on
`main` do not hit it. If windows land, take the target's buffer from the same
resolver the views use.
