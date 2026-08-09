#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>

typedef const char *(*probe_fn)(const char *model_path, int runs);

int main(int argc, char **argv) {
  if (argc < 2 || argc > 3) {
    fprintf(stderr, "usage: %s MODEL.om [runs]\n", argv[0]);
    return 2;
  }

  const int runs = argc == 3 ? atoi(argv[2]) : 1;
  void *library = dlopen("libparakeet_nnrt.so", RTLD_NOW | RTLD_LOCAL);
  if (library == NULL) {
    fprintf(stderr, "dlopen failed: %s\n", dlerror());
    return 3;
  }

  dlerror();
  probe_fn probe = (probe_fn)dlsym(library, "parakeet_nnrt_probe_json");
  const char *symbol_error = dlerror();
  if (symbol_error != NULL || probe == NULL) {
    fprintf(stderr, "dlsym failed: %s\n",
            symbol_error == NULL ? "unknown error" : symbol_error);
    dlclose(library);
    return 4;
  }

  const char *result = probe(argv[1], runs);
  if (result == NULL) {
    fprintf(stderr, "probe returned null\n");
    dlclose(library);
    return 5;
  }

  puts(result);
  dlclose(library);
  return 0;
}
