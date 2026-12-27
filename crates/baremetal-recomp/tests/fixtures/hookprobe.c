/* A function called through a pointer while its caller has live data on the stack. Own code. */
#define X __declspec(dllexport)
typedef unsigned long long u64;
typedef unsigned u32;

X u64 carrier(u64 x) { return x * 3; }

X u64 live(u64 (*f)(u64), u64 x) {
  volatile u64 kept[16];
  for (u32 i = 0; i < 16; i++) kept[i] = x + i;
  u64 r = f(x);
  for (u32 i = 0; i < 16; i++) r += kept[i];
  return r;
}

int DllMain(void *h, u32 r, void *x) {
  (void)h;
  (void)r;
  (void)x;
  return 1;
}
