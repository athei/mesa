/*
 * Copyright 2026 LunarG, Inc.
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_COMPILE_QUEUE_H
#define KK_COMPILE_QUEUE_H 1

#include "c11/threads.h"
#include "util/list.h"
#include "util/u_atomic.h"

#include <stdbool.h>
#include <stdint.h>

struct kk_device;

#define KK_COMPILE_MAX_THREADS 32u

enum kk_compile_state {
   /* Also the state of a job that was never queued */
   KK_COMPILE_DONE = 0,
   KK_COMPILE_QUEUED,
   KK_COMPILE_RUNNING,
};

/* A compile in Metal, part of what it compiles for. Only the queue changes
 * the fields once the job is queued. */
struct kk_compile_job {
   /* Runs once, on a thread of the queue or on the first one that waits */
   void (*run)(struct kk_device *dev, struct kk_compile_job *job);
   /* Frees what the job is part of, when its owner left it to the queue */
   void (*destroy)(struct kk_device *dev, struct kk_compile_job *job);
   struct list_head link;
   uint32_t state;
   bool orphaned;
};

/* The compiles no call waits for. The number of jobs has no limit, so that
 * queueing one never waits.
 *
 * Threads start with the jobs that need them and stay until the device is
 * destroyed. Without a job they sleep on a condition.
 *
 * This is not a util_queue, which joins its threads when the process exits:
 * Wine kills the program's threads before that, also one inside Metal, and a
 * compile that waits for a lock such a thread held would never end. */
struct kk_compile_queue {
   mtx_t lock;
   cnd_t added;
   cnd_t finished;
   struct list_head jobs;
   uint32_t job_count;
   uint32_t idle_threads;
   uint32_t thread_count;
   uint32_t max_threads;
   bool stopped;
   thrd_t threads[KK_COMPILE_MAX_THREADS];
};

static inline bool
kk_compile_job_is_done(const struct kk_compile_job *job)
{
   return p_atomic_read(&job->state) == KK_COMPILE_DONE;
}

void kk_compile_queue_init(struct kk_device *dev);

/* Ends the threads after the compiles they are running and frees the orphaned
 * jobs. The other queued jobs stay until they are waited for or removed. */
void kk_compile_queue_stop(struct kk_device *dev);
void kk_compile_queue_finish(struct kk_device *dev);

void kk_compile_queue_add(struct kk_device *dev, struct kk_compile_job *job);

/* Returns once the job is done. One that no thread has started runs here, so
 * this never waits for the jobs before it. */
void kk_compile_queue_wait(struct kk_device *dev, struct kk_compile_job *job);

/* Before its owner frees a job. False when the job is not done and may_orphan
 * is set: the queue finishes it, for Metal's cache, and destroys it. */
bool kk_compile_queue_remove(struct kk_device *dev, struct kk_compile_job *job,
                             bool may_orphan);

#endif /* KK_COMPILE_QUEUE_H */
