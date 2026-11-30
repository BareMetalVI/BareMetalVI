# `BAREMETAL_AMBIENT`

Use a stand-in for indirect light when the ray-tracing structure builder is off.

## Default

Unset. The host does not insert ambient passes.

## Values

`1` replaces the probe resolve output with warm ambient light. It can follow the sky and uses depth to shade creases. It also bounds reflections. `estimate` derives light from the radiance cache and bounds atmospheric scattering. Set the mode before launch. Unset or `0` disables it.

The host recognizes named shader containers. Supply the matching switches below for containers with stripped names. Check the log for `native ambient pass encoded` and the expected stages. The stand-in needs no shader-cache rebuild.

For the default console pipeline profile, start with these pass selectors. Check the first-bind
and ambient stage log entries after changing the profile or build.

```sh
export BAREMETAL_AMBIENT=1
export BAREMETAL_AMBIENT_PASS=546300fd7f197dfe:5.22
export BAREMETAL_AMBIENT_REFLECT_PASS=2843d1ad7bad2a96:5.5
export BAREMETAL_AMBIENT_SKY_PASS=816c71f1835ba589
```

In estimate mode, the same profile can select the radiance and scattering passes explicitly.

```sh
export BAREMETAL_AMBIENT=estimate
export BAREMETAL_AMBIENT_RADIANCE_PASS=bbdaa9795ee289a6:5.2
export BAREMETAL_AMBIENT_AIR_PASS=7642806bb14db28e:5.4
```

## Measurement

Three 240-second bedroom runs used the RT-off profile, compute buffer barriers, and a warm cache.
Near-white coverage in the final drawable was 48.11% with ambient off and 6.18% with ambient on
before the depth-plane correction. With the correction, a view toward the doorway measured 0.09%.
A second doorway angle measured 0.47%. Camera pose varied between the runs.
Median FPS after world rendering began was 3.01 with the switch off and 3.21 with the final build.

The final 70% exterior run measured 8.45% near-white overall and 0.02% in the lower 60%
of the drawable. Road, vehicle and building details remained visible.

## Origin

The native ambient port extends the dispatch hooks from #246. See #54.
