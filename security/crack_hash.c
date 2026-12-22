/* Threat 3: why 001's "hashed sender ID" was not private.
   Tries every 07xxxxxxxxx number until the SHA-256 matches. Uses an Ofcom drama number, which is never allocated.
   gcc -O3 -march=native -fopenmp crack_hash.c -lcrypto -o crack_hash && ./crack_hash 07700900123 */
#include <openssl/evp.h>
#include <openssl/sha.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#define OPENSSL_SUPPRESS_DEPRECATED
int main(int argc, char **argv) {
  const char *secret = argc > 1 ? argv[1] : "07700900123";
  unsigned char target[32]; SHA256((const unsigned char *)secret, strlen(secret), target);
  printf("hash sent to the bank: "); for (int i = 0; i < 32; i++) printf("%02x", target[i]); puts("");
  struct timespec a, b; clock_gettime(CLOCK_MONOTONIC, &a);
  volatile long found = -1;
  #pragma omp parallel for schedule(dynamic, 1000)
  for (long block = 0; block < 100000; block++) {
    if (found >= 0) continue;
    SHA256_CTX c; unsigned char d[32]; char s[12];
    for (long n = block * 10000; n < (block + 1) * 10000; n++) {
      s[0] = '0'; s[1] = '7'; long v = n; for (int i = 10; i > 1; i--) { s[i] = '0' + v % 10; v /= 10; }
      SHA256_Init(&c); SHA256_Update(&c, s, 11); SHA256_Final(d, &c);
      if (!memcmp(d, target, 32)) { found = n; break; }
    }
  }
  clock_gettime(CLOCK_MONOTONIC, &b);
  printf("recovered number:      07%09ld\ntime taken:            %.0f seconds\n", found, (b.tv_sec - a.tv_sec) + (b.tv_nsec - a.tv_nsec) / 1e9);
}
