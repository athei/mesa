/*
 * Copyright 2026 LunarG, Inc.
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_compile_queue.h"

#include "kk_device.h"

#include "util/u_atomic.h"
#include "util/u_cpu_detect.h"
#include "util/u_thread.h"

/* With the lock held */
static struct kk_compile_job *
kk_compile_queue_take(struct kk_compile_queue *queue,
                      struct kk_compile_job *job)
{
   assert(job->state == KK_COMPILE_QUEUED);
   list_del(&job->link);
   queue->job_count--;
   job->state = KK_COMPILE_RUNNING;
   return job;
}

/* Runs a job this thread took. Its owner may free it once it is done. */
static void
kk_compile_queue_run(struct kk_device *dev, struct kk_compile_job *job)
{
   struct kk_compile_queue *queue = &dev->compile_queue;

   job->run(dev, job);

   mtx_lock(&queue->lock);
   const bool orphaned = job->orphaned;
   p_atomic_set(&job->state, KK_COMPILE_DONE);
   cnd_broadcast(&queue->finished);
   mtx_unlock(&queue->lock);

   if (orphaned)
      job->destroy(dev, job);
}

static int
kk_compile_thread(void *data)
{
   struct kk_device *dev = data;
   struct kk_compile_queue *queue = &dev->compile_queue;

   u_thread_setname("kk:compile");

   mtx_lock(&queue->lock);
   while (true) {
      while (!queue->stopped && list_is_empty(&queue->jobs)) {
         queue->idle_threads++;
         cnd_wait(&queue->added, &queue->lock);
         queue->idle_threads--;
      }
      if (queue->stopped)
         break;

      struct kk_compile_job *job = kk_compile_queue_take(
         queue, list_first_entry(&queue->jobs, struct kk_compile_job, link));
      mtx_unlock(&queue->lock);
      kk_compile_queue_run(dev, job);
      mtx_lock(&queue->lock);
   }
   mtx_unlock(&queue->lock);

   return 0;
}

void
kk_compile_queue_init(struct kk_device *dev)
{
   struct kk_compile_queue *queue = &dev->compile_queue;

   mtx_init(&queue->lock, mtx_plain);
   cnd_init(&queue->added);
   cnd_init(&queue->finished);
   list_inithead(&queue->jobs);

   /* Compiles on every CPU make frames of the program late that another thread
    * draws meanwhile, so one in eight stays free. A much lower limit slows down
    * programs that create on many threads: without the queue each of those
    * compiled. */
   const int cpus = util_get_cpu_caps()->nr_cpus;
   queue->max_threads =
      CLAMP(cpus - cpus / 8, 1, (int)KK_COMPILE_MAX_THREADS);
}

void
kk_compile_queue_stop(struct kk_device *dev)
{
   struct kk_compile_queue *queue = &dev->compile_queue;

   mtx_lock(&queue->lock);
   queue->stopped = true;
   cnd_broadcast(&queue->added);
   mtx_unlock(&queue->lock);

   for (uint32_t i = 0u; i < queue->thread_count; i++)
      thrd_join(queue->threads[i], NULL);
   queue->thread_count = 0u;

   list_for_each_entry_safe(struct kk_compile_job, job, &queue->jobs, link) {
      if (!job->orphaned)
         continue;
      kk_compile_queue_take(queue, job);
      job->destroy(dev, job);
   }
}

void
kk_compile_queue_finish(struct kk_device *dev)
{
   struct kk_compile_queue *queue = &dev->compile_queue;

   cnd_destroy(&queue->finished);
   cnd_destroy(&queue->added);
   mtx_destroy(&queue->lock);
}

void
kk_compile_queue_add(struct kk_device *dev, struct kk_compile_job *job)
{
   struct kk_compile_queue *queue = &dev->compile_queue;

   mtx_lock(&queue->lock);
   job->state = KK_COMPILE_QUEUED;
   list_addtail(&job->link, &queue->jobs);
   queue->job_count++;

   if (!queue->stopped && queue->job_count > queue->idle_threads &&
       queue->thread_count < queue->max_threads &&
       u_thread_create(&queue->threads[queue->thread_count], kk_compile_thread,
                       dev) == thrd_success)
      queue->thread_count++;

   cnd_signal(&queue->added);
   mtx_unlock(&queue->lock);
}

void
kk_compile_queue_wait(struct kk_device *dev, struct kk_compile_job *job)
{
   struct kk_compile_queue *queue = &dev->compile_queue;

   if (p_atomic_read(&job->state) == KK_COMPILE_DONE)
      return;

   mtx_lock(&queue->lock);
   if (job->state == KK_COMPILE_QUEUED) {
      kk_compile_queue_take(queue, job);
      mtx_unlock(&queue->lock);
      kk_compile_queue_run(dev, job);
      return;
   }
   while (job->state != KK_COMPILE_DONE)
      cnd_wait(&queue->finished, &queue->lock);
   mtx_unlock(&queue->lock);
}

bool
kk_compile_queue_remove(struct kk_device *dev, struct kk_compile_job *job,
                        bool may_orphan)
{
   struct kk_compile_queue *queue = &dev->compile_queue;

   if (p_atomic_read(&job->state) == KK_COMPILE_DONE)
      return true;

   mtx_lock(&queue->lock);
   if (may_orphan && !queue->stopped && job->state != KK_COMPILE_DONE) {
      job->orphaned = true;
      mtx_unlock(&queue->lock);
      return false;
   }
   if (job->state == KK_COMPILE_QUEUED) {
      kk_compile_queue_take(queue, job);
      job->state = KK_COMPILE_DONE;
   }
   while (job->state != KK_COMPILE_DONE)
      cnd_wait(&queue->finished, &queue->lock);
   mtx_unlock(&queue->lock);
   return true;
}
