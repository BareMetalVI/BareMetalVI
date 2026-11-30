# `BAREMETAL_EVENT_SHADOW`

`BAREMETAL_EVENT_SHADOW=1`: with the write log, compare texture polling with recorded ranges. Polling still controls uploads. Look for cumulative `texture event shadow totals` by class and source, plus sampled miss details. First reads establish baselines. A changed read counts once per upload, with the latest preceding overlap as its source. Unchanged whole reads count false predictions. Overflow marks missing history. Frame timing adds counts and summed lead time in milliseconds.

Off by default. Set `1` to enable it with `BAREMETAL_WRITE_LOG=1`.

## Measurement

Runtime coverage and logging overhead are unmeasured.

Added in [#449](https://github.com/BareMetalVI/BareMetalVI/pull/449).
