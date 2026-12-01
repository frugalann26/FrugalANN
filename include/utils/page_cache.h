// Modified by the FrugalANN authors.
#ifndef PAGE_CACHE_H_
#define PAGE_CACHE_H_

#ifdef FRUGALANN
#include <atomic>
#endif
#include <cstring>
#include <cstdint>
#include "utils.h"
#include "utils/libcuckoo/cuckoohash_map.hh"

namespace pipeann {
  // User-space page cache for update acceleration (in fact it's a buffer)
  // only used for write-write, ensure that disk has a consistent state
  // expect a lock-free read

  struct PageCacheItem {
    uint8_t *buf;
    uint64_t ref_cnt;

    // use lock!
    uint64_t ref() {
      return ++ref_cnt;
    }

    // use lock!
    uint64_t deref() {
      return --ref_cnt;
    }
  };

  union PageCacheKey {
    struct {
      uint32_t block_no;
      int fd;
    };
    uint64_t raw;

    PageCacheKey(int fd, uint32_t block_no) : block_no(block_no), fd(fd) {
    }

    static PageCacheKey from_raw(uint64_t raw) {
      return PageCacheKey(raw);
    }

   private:
    PageCacheKey(uint64_t raw) : raw(raw) {
    }
  };

  struct PageCache {
    // max file size: SECTOR_LEN * 4GB = 16TB.
    bool get(PageCacheKey key, uint8_t *value, bool ref = false) {
      bool ret = cache.update_fn(key.raw, [&](PageCacheItem &v) {
        memcpy(value, v.buf, SECTOR_LEN);
        if (ref) {
          v.ref();
        }
      });
      return ret;
    }

    bool put(PageCacheKey key, uint8_t *value, bool ref = false) {
      return cache.upsert(key.raw, [&](PageCacheItem &v, libcuckoo::UpsertContext ctx) {
        if (ctx == libcuckoo::UpsertContext::NEWLY_INSERTED) {
          v = PageCacheItem{.buf = new uint8_t[SECTOR_LEN], .ref_cnt = 0};
        }
        if (ref) {
          v.ref();
        }
        memcpy(v.buf, value, SECTOR_LEN);
#ifdef FRUGALANN
        writes_[stripe(key)].fetch_add(1);
#endif
      });
    }

#ifdef FRUGALANN
    // Sum of the put counters on these pages' stripes, sampled before a lookup and rechecked by put_read().
    uint64_t write_count(int fd, uint64_t first_block, uint64_t n_blocks) const {
      uint64_t count = 0;
      for (uint64_t i = 0; i < n_blocks; ++i) {
        count += writes_[stripe(PageCacheKey(fd, (uint32_t) (first_block + i)))].load();
      }
      return count;
    }

    // References the cached page, or caches this read of it unless write_count() changed since the lookup.
    bool put_read(PageCacheKey key, uint8_t *value, uint64_t first_block, uint64_t n_blocks, uint64_t count_at_lookup) {
      bool referenced = true;
      cache.uprase_fn(key.raw, [&](PageCacheItem &v, libcuckoo::UpsertContext ctx) {
        if (ctx == libcuckoo::UpsertContext::NEWLY_INSERTED) {
          if (write_count(key.fd, first_block, n_blocks) != count_at_lookup) {
            referenced = false;
            return true;
          }
          v = PageCacheItem{.buf = new uint8_t[SECTOR_LEN], .ref_cnt = 0};
          memcpy(v.buf, value, SECTOR_LEN);
        }
        v.ref();
        return false;
      });
      return referenced;
    }
#endif

    bool deref(PageCacheKey key) {
      bool ret = cache.uprase_fn(key.raw, [&](PageCacheItem &v, libcuckoo::UpsertContext ctx) {
        if (ctx == libcuckoo::UpsertContext::NEWLY_INSERTED) {
          LOG(ERROR) << "PageCache: deref a non-exist fd: " << key.fd << " block_no: " << key.block_no;
          return true;
          __builtin_trap();
        }
        uint64_t refs = v.deref();
        if (refs == 0) {
          delete[] v.buf;
        }
        return refs == 0;
      });
      return ret;
    }

    void clear() {
      cache.clear();
    }
    libcuckoo::cuckoohash_map<uint64_t, PageCacheItem> cache;

#ifdef FRUGALANN
   private:
    static constexpr int kStripeBits = 16;
    static constexpr uint64_t kWriteStripes = 1ull << kStripeBits;
    static uint64_t stripe(PageCacheKey key) {
      return (key.raw * 0x9E3779B97F4A7C15ull) >> (64 - kStripeBits);
    }
    // bumped while the key's bucket lock is held, as is the check in put_read()
    std::atomic<uint64_t> writes_[kWriteStripes]{};
#endif
  };

  inline PageCache cache;
}  // namespace pipeann

#endif  // PAGE_CACHE_H_