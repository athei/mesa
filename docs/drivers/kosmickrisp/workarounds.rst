KosmicKrisp workarounds
#######################

This file documents the relevant issues found in either Metal, the MSL
compiler or any other component we have no control over that needed to be
worked around to accomplish Vulkan conformance.

All workarounds must be documented here and no code comment info should be
provided other than the name ``KK_WORKAROUND_#``.

Once a workaround was removed from the code, the code comment will be
removed but the documentation here will be kept.

Template
========

Use the following template to create documentation for a new workaround:

.. code-block::

   KK_WORKAROUND_#
   ---------------
   | macOS version:
   | Metal ticket:
   | Metal ticket status:
   | CTS test failure/crash:
   | Comments:
   | Log:

``macOS version`` needs to have the OS version with which it was found.

``Metal ticket`` needs to be either the Metal ticket number with the GitLab
handle of the user that reported the ticket or ``Unreported``.

``Metal ticket status`` needs to be either ``Fixed in macOS # (Build hash)``,

``Waiting resolution`` or empty if unreported. If Apple reported that the issue
was fixed, but no user has verified the fix, append ``[Untested]``.
``CTS test failure/crash`` (remove ``failure`` or ``crash`` based on test
behavior) needs to be the name of the test or test family the issue can be
reproduced with.

``Comments`` needs to include as much information on the issue and how the
workaround fixes it.

``Log`` needs to have the dates (yyyy-mm-dd, the only correct date format) with
info on what was updated.

Workarounds
===========

KK_WORKAROUND_29
----------------
| macOS version: 27.3.1
| Metal ticket: FB26139505
| Metal ticket status: Waiting resolution
| CTS test failure: ``dEQP-VK.pipeline.monolithic.multisample.misc.dynamic_rendering.multi_renderpass.r8g8b8a8_unorm_r16g16b16a16_sfloat_r32g32b32a32_uint_d16_unorm.random_160``, about 1 of 40 runs, and ``random_180`` of the same group
| Comments:

A render pass that loads attachments with 8 samples and resolves some of them can
store wrong samples, both of those attachments and of others that it only stores.
What it resolves is right, but whatever loads or samples the multisampled texture
later finds a wrong block of 4x4 pixels, at an edge of the image that is inside a
tile. Seen on an M5 Max, with several draws and shading per sample. Rounds of a
Metal program with a wrong block:

================================================== ==============
Pass                                               Wrong
================================================== ==============
8 samples, stores and resolves                     264 of 43676
4 samples, stores and resolves                     0 of 44899
2 samples, stores and resolves                     0 of 54698
8 samples, resolves two attachments, stores others 54 of 63159
8 samples, resolves two attachments, stores none   0 of 52625
8 samples, only stores, a later one resolves       0 of 45851
8 samples, clears them, stores and resolves        0 of 247031
================================================== ==============

The attachments are cleared in passes of their own there, but for the last row.
The load action DontCare leaves the content undefined, so these rounds compare
what the pass resolves with what a later one resolves from the stored samples:

================================================== ==============
Load actions of a pass, 8 samples                  Wrong
================================================== ==============
Load                                               344 of 87141
Load for one color, DontCare for the rest          13 of 57828
DontCare                                           0 of 102041
Clear                                              0 of 65175
================================================== ==============

Barriers between the passes do not help, whatever their stages and visibility. A
new command buffer between them makes it rarer.

So a Metal render pass that loads an attachment resolves none with 8 samples. A
shader does that after the pass. DontCare loads nothing, which
``VK_ATTACHMENT_LOAD_OP_NONE`` also becomes if the attachment is stored. The
driver decides it for each Metal pass: when it splits a render pass, the parts
after the first load what the one before has stored, also if the application
clears the attachments. The first part resolves even then, as Metal does not
allow a pass with a resolve texture to only store, and the shader does it again
at the end. A suspended render pass leaves the resolve to the one that resumes
it, which loads the attachments.

``MESA_KK_DISABLE_WORKAROUNDS=29`` turns it off.

| Log:
| 2026-12-26: Workaround implemented and reported to Apple
| 2026-12-31: Left out for passes that load nothing

KK_WORKAROUND_28
----------------
| macOS version: 27.3.1
| Metal ticket: Unreported
| Metal ticket status:
| CTS test failure: none, no test has as many workgroups wait for each other
| Comments:

Workgroups that wait in a loop for others can keep one that has work from
running, and the dispatch ends with a GPU timeout. Seen on an M5 Max with 40
cores and shaders whose workgroups take places in a queue in device memory and
wait until another one has written there, such as the culling of Unreal Engine
5's Nanite. The longer a turn of the loop, the fewer workgroups it takes. The
most that finished in 20 of 20 runs, of 4096 in parts:

========================= ======== ======
Threads of a workgroup    Finished Failed
========================= ======== ======
32                        2560
64                        960      1280
128                       480      640
256                       320      640
64, with 2 KB of memory   960
64, with 4 KB of memory   640
64, with 8 KB of memory   480
64, with 16 KB of memory  240      640
========================= ======== ======

A direct dispatch of such a shader is split into parts with a barrier between
them. A part has 256 threads and 32 KB of threadgroup memory for each GPU core,
and at least one workgroup, so 160 workgroups of 64 threads on 40 cores. A
dispatch of more than 4096 parts stays whole, which are 655360 workgroups of 64
threads on 40 cores, and so do generated ones. If the number of cores is
unknown, 8 are assumed.

The size of an indirect or predicated dispatch is known on the GPU only, so a
kernel writes the sizes of a fixed number of parts: as many as 4096 workgroups
need, but 8 to 64. These are 26 for 64 threads on 40 cores. Parts that are not
needed are empty. With more workgroups the parts grow, so from about 14000
workgroups of 64 threads on 40 cores the dispatch may fail again. With 26 parts
an indirect dispatch of 64 workgroups takes 32 us instead of 21, and one of 4096
that do not wait takes 0.87 ms instead of 0.78, about as long as in direct parts.

Other shaders take fewer workgroups than those in the table. Two culling kernels
of a game, run alone on nodes without children, finished with up to 560
workgroups of 64 threads. With 640 they took up to 2.6 s or did not finish,
instead of 0.4 ms. Twelve variants of the shader in the table, which keep 0 to
224 words alive over the loop, finished with 480 in 10 of 10 runs. With 640,
those with 48 to 96 words finished in 0 to 2 of 10 runs. With 560, the one with
64 words finished in 9. Nothing that Metal reports tells such shaders apart:
``maxTotalThreadsPerThreadgroup`` is 1024 for all of them, and
``recommendedPersistentThreadgroupsPerGridForThreadsPerThreadgroup:`` returns 0.
``forwardProgressUsage`` does not help. ``optimizeForPersistentKernel`` cures the
kernels when there are many nodes, but not when each workgroup has one, where a
kernel that finished with 640 workgroups no longer did, and it does not cure the
shader in the table. So the part is at most a third of what finished in every
run, in all rows and with these shaders.

1440 workgroups of the culling kernels take 0.35 ms of GPU time in 9 parts,
against 0.18 and 0.29 ms in parts of 480, and 4096 take 0.55 ms in 26 parts.

Not measured: other GPUs, more than 256 threads a workgroup, where one workgroup
a core is more than 256 threads a core, and many live words together with much
threadgroup memory.

``kk_nir_takes_from_queue`` finds the shaders. In each loop with a coherent load
or an atomic whose result is used, the shader has to load from a place that an
atomic of its own gave it, and it must not read which workgroup it is. A loop
with a fixed number of turns cannot wait if all loops in it have one too, so
its accesses count for the loop around it. A loop in which all workgroups of a
dispatch meet does not load from such a place, and stays whole. A split one
would never end.

A queue that ends when a counter says that all workgroups are idle is split too,
as nothing tells that counter from one of the work that is left. It then hangs
with more workgroups than a part has. Without the split it can run up to the
number that fits on the GPU at one time, 1920 of 64 threads on 40 cores.

A queue in which a workgroup waits for a place that a later workgroup claims is
split too and hangs in the same way, for example if those that take the first
places wait for all others to write.

``MESA_KK_DISABLE_WORKAROUNDS=28`` turns the split off.

| Log:
| 2026-12-25: Workaround implemented

KK_WORKAROUND_27
----------------
| macOS version: 27.3.1
| Metal ticket: Unreported
| Metal ticket status:
| CTS test failure: none, no test writes an image with forced early tests at
  more than one sample
| Comments:

A fragment function with ``[[early_fragment_tests]]`` loses every
``texture.write()`` if the render target has more than one sample, of a texture
buffer as well as of a 2D, 3D or cube texture, with and without a depth test.
Seen on M5 with 2, 4 and 8 samples. At one sample the writes are there. Texture
atomics, ``atomic_store()`` and stores through device pointers are not affected.

The attribute is left out if the pipeline has no depth, depth bounds or stencil
test, as the shader then runs for the same samples without it. An occlusion
query counts the samples that pass forced early tests, also those the shader
discards later. So the attribute stays if the shader or the pipeline can take
samples away: a discard, a sample mask, alpha to coverage or stippled lines. It
also stays for a shader with a loop that may wait for its own write.

Where the attribute stays, a store to an R32_UINT or R32_SINT view is an
``atomic_store()``. The descriptor says if the texture is made for atomics.
Stores of other formats are still lost. For R32G32_UINT Metal has only a 64-bit
``atomic_min()`` and ``atomic_max()``. A store of 0 with one and of the value
with the other is not one write: another thread can see the 0 in between.

KK_WORKAROUND_26
----------------
| macOS version: 27.3.1
| Metal ticket: FB26117193
| Metal ticket status: Waiting resolution
| CTS test crash:
| Comments:

The compiler service crashes on some compute shaders with a branch that the MSL
compiler can tell never runs. ``newComputePipelineState`` then fails with
``XPC_ERROR_CONNECTION_INTERRUPTED``, and the compiles of other threads can fail
with it. Seen on M5, from MSL source, with shaders that set a state to 0, 1 or 2
and test for each of the three in nested ifs, with code behind the last else:

.. code-block:: c

   uint state = 0;
   if (a)
      state = b ? 2 : 1;
   bool is0 = state == 0, is1 = state == 1, is2 = state == 2;
   if (is0) {
   } else if (is1) {
   } else if (is2) {
   } else {
      /* never runs */
   }

Most shaders of this form compile. The ones that crash have enough arithmetic
behind the last else, and the comparisons in front of the first if. Small ones
crash with fast and relaxed math only, a large one with safe math too. They
compile when the state also depends on a value the compiler does not know.

NIR keeps such a branch, because no single comparison is constant.
``msl_nir_opt_known_branches`` collects the constants the compared integer can
be and drops those that the ifs around the branch rule out. When all that are
left give the same answer, it makes the condition constant, and
``nir_opt_dead_cf`` removes the branch. Branches that never run for another
reason, e.g. the range of a value, stay in the MSL.

| Log:
| 2026-12-24: Workaround implemented

KK_WORKAROUND_25
----------------
| macOS version: 27.3.1
| Metal ticket: FB26113658
| Metal ticket status: Waiting resolution
| CTS test failure:
| Comments:

``popcount`` and ``clz`` of a 32-bit value count only its low 16 bits when the
MSL compiler knows that the value is sign-extended from 16 bits or from a bool,
e.g. ``popcount(int(short(x)))``, ``clz(int(x << 16) >> 16)`` or
``popcount(a > b ? ~0u : 0u)``. The same happens after such a value was widened
to 64 bits. Seen on M5, in MSL source and in a metallib, in every math mode.
``ctz`` and ``reverse_bits`` of the same values are right.

Print ``popcount(reverse_bits(x))`` and ``ctz(reverse_bits(x))`` for all 32-bit
and 64-bit values. This costs one more operation per count. Values of 8 and 16
bits keep ``popcount(x)``: they have no bits above the low 16 to lose, and the
counts of negative ones, of 8-bit values extended to 16 bits and of masks were
right.

The count of a selection between two constants, like the last example, does not
reach MSL, because ``nir_opt_constant_folding`` makes it a selection between two
counts. Without that pass and this workaround it is wrong. Counts of masks from
a branch, a loop or a nested selection do reach MSL. They were right without the
workaround, but nothing guarantees that.

| Log:
| 2026-12-24: Workaround implemented

KK_WORKAROUND_24
----------------
| macOS version: 27.3.1
| Metal ticket: FB26119371
| Metal ticket status: Waiting resolution
| CTS test failure:
| Comments:

When the last mapping updates of a queue unmap tiles of a placement sparse
buffer, or of a texture with shader write usage, a command buffer after them may
still read the old memory through these tiles and write to it. A barrier after
the resource state stage and a shared event only make this rarer. Seen on M5 Max.
Maps were never late. Color textures without shader write usage are not affected:
shader reads, render pass clears and copies from a buffer were right with them,
where the same clears and copies into textures with that usage went to unmapped
memory.

The unmaps were in time when a map of another page of the same resource, or of a
page of another sparse buffer, followed them. So after such unmaps map the page
of a spare sparse buffer. This has to come before the updates of textures without
shader write usage, since Metal can stall the queue when a buffer is mapped after
them.

| Log:
| 2026-12-23: Workaround implemented

KK_WORKAROUND_23
----------------
| macOS version: 27.3
| Metal ticket: FB26119374 (reads once for all samples of a pixel)
| Metal ticket status: Waiting resolution
| CTS test failure:
| Comments:

On Apple GPUs a plain read of device memory marked ``coherent`` can keep
returning old contents for as long as the dispatch runs, even though another
workgroup has written there since. Barriers and fences do not change that, but an
atomic read does return the new contents. A shader whose workgroups hand work to
each other through a buffer can therefore wait without end for an item that is
already there. The driver turns such reads of buffers into atomic reads of 32-bit
words.

Coherent stores of 32-bit values become atomic too, and vectors are split into
their components. Other sizes are left alone. This does not help threadgroups
that the GPU does not run while the others wait for them.

A ``texture.read()`` in a loop has the same problem, on 2D textures and texture
buffers, with ``memory_coherence_device`` too. A threadgroup that waits for
another one to store to a texel sees the store after tens of thousands of turns,
or not before the loop's limit:

.. code-block:: c

   while (t.read(p).x == 0) {}

Metal has no atomic load for every texture an image can have, so put a
``texture.fence()`` before the coherent loads that are in a loop. Only a
``read_write`` texture has it, so such a load uses one also if the shader only
reads the image. A sparse load of such an image does not, since its texture can
lack shader write usage, and gets no fence. Loads in vertex functions are left
alone. Metal aborts those after about 20 ms, and a fence in each turn could take
a long loop over that.

On a target with more than one sample Metal runs a fragment function that uses
the sample or writes memory in a loop over the samples of the pixel. It takes a
read out of that loop, and the fence with it, if the coordinate is the same for
all samples. The wait above then never ends, and a read behind a lock, a store or
a barrier returns what was there before the draw.

Add ``sample_id >> 8``, which is always 0, to the first coordinate of the
coherent loads that get a fence, and of those that a store, an atomic or a
barrier of the function can run before. The others stay once per pixel, since
Metal then does all that follows from the load once too.

Do the same for a load that is not coherent if a store or an atomic of the
function to the same image, or to one that may be the same, can run before it. It
returned the old value too.

Metal takes a buffer load out of the loop as well. A shader that repeats a
compare-exchange on a buffer until it takes place then compared with the value
from before the exchange of the first sample, without end. In a shader with such
a loop, add the 0 to the address of the buffer loads that are in loops. Metal
left bounded loads (``robustBufferAccess``) where they are, as measured, but they
get the 0 too.

Metal also takes a SIMD-group operation out of that loop if its operand is the
same for all samples. It then has the threads that do not run for this sample
too, and ``simd_broadcast_first()`` can return the value of one of those. The
lock of the 64-bit atomics chose such a thread to take the lock for the
SIMD-group, which then waited without end. So choose it from a ``simd_or()`` of
``(1 << thread) + (sample_id >> 8)``. That Metal keeps this one in the loop is
measured (macOS 27.3.1), not documented: it folded an operand made from the
sample's coverage.

Add the same 0 to the operands of the SIMD-group operations in a fragment shader
that runs per sample and writes memory, and in the counter of a pipeline
statistics query. Those of a shader that runs once per pixel are left alone.

| Log:
| 2026-12-22: Workaround implemented
| 2026-12-24: Fences before coherent texture loads in loops
| 2026-12-24: Coherent texture loads per sample
| 2026-12-24: Texture loads behind a write of the same function per sample
| 2026-12-25: The lock of 64-bit atomics per sample
| 2026-12-26: SIMD-group operations of a shader that runs per sample

KK_WORKAROUND_22
----------------
| macOS version: 27.3 (26C62)
| Metal ticket: FB25499479 (@nivogli)
| Metal ticket status: Waiting resolution
| CTS test failure:
| Comments:

When a 32-bit value is shifted left, or multiplied by a power of two, and then
widened and added to a 64-bit address, the MSL compiler may keep the bits the
shift drops. Seen on M5 when the value comes from a select or a branch with a
subtraction on one side, e.g. ``b ? x : max(x, 255u) - 223u``. The widening does
not have to be spelled out, adding the 32-bit offset to a pointer or to a
``ulong`` address is enough. Loads return 0 and stores are dropped. A GDeflate
decoder that reads its lookup tables this way never ends.

The same happens when the index is masked instead and shifted after it was
widened, ``base + (ulong(x & 0x3fffffffu) << 2)``. Both forms go wrong for shifts
of 1 to 4. Shifts of 5 to 7 are right with loads of 4 and 8 bytes, so the
addresses of texture handles, 32 or 64 bytes apart, need no workaround.

Shift the offset back down in 32 bits and index a pointer to elements of that
size instead, ``(device uint*)(base) + (offset >> 2u)``. The offset must be known
to be a multiple of the element size, so offsets into tables of 8-bit values,
and offsets added to a global address without known zero low bits, are left
alone. An index that is shifted in 64 bits indexes a pointer to arrays of
``1 << n`` bytes, ``(device uchar(*)[4])(base) + ulong(x)``.

A load that is checked against the size of its buffer checks the shifted offset
as well, ``(offset >> 2u) < (size >> 2u)``, in units of up to 16 bytes that
divide the size of the load. With a check in bytes the shader needs the offset
in two forms, which costs GPU time in shaders that mostly load from buffers.

| Log:
| 2026-12-22: Workaround implemented
| 2026-12-25: Loads checked against the size of their buffer check the shifted offset

KK_WORKAROUND_20
----------------
| macOS version: 26
| Metal ticket: Unreported
| Metal ticket status: Fixed in macOS 27
| CTS test failure:
| Comments:

Allocating more than ``recommendedMaxWorkingSetSize`` and making it resident
runs into a kernel panic on macOS 26. Guard against allocations that go over
the limit allowing only 95% usage. If multiple processes allocate below the
limit, applications may still run into the kernel panic, but that is outside
of our scope to fix.

| Log:
| 2026-11-16: Workaround implemented

KK_WORKAROUND_19
----------------
| macOS version: 26 and 27
| Metal ticket: FB25516856 (@aitor)
| Metal ticket status: Waiting resolution
| CTS test failure: ``dEQP-VK.clipping.*vert_tess_geom*`` and ``dEQP-VK.tessellation.geometry_interaction.*``
| Comments:

Only affects M1/2. When a kernel has enough register pressure, the compiler may
spill registers to threadgroup memory. Whether it does depends on the pipeline's
``maxTotalThreadsPerThreadgroup``. Under ``dispatchThreadsWithIndirectBuffer:``,
only the first few bytes of a threadgroup's spill area work and spilled values
beyond that read back as zero. A simple workaround is to add a 16 byte
``[[threadgroup(0)]]`` argument and a conditional read and write in the shader
that will never execute to stop the compiler from spilling.

KK_WORKAROUND_18
----------------
| macOS version: 26.x
| Metal ticket: Not reported
| Metal ticket status:
| CTS test failure: ``dEQP-VK.memory_model.message_passing.ext.u32.noncoherent.atomic_fence.atomicwrite.queuefamily.payload_local.buffer.guard_local.physbuffer.comp`` and similars
| Comments:

Tests fail because they get stale reads after a memory barrier. Potentially caused by
a bug in the MSL compiler or a hardware bug in M3+. Worked around by adding a device load
post barrier used as a conditional for a duplicated barrier that will never be read.

It stays on in macOS 27, as ``guard_local.image.frag`` cases still failed now and then
without it on an M5 with macOS 27.2.

From M5 on (Apple family 10) barriers of a workgroup do not get it. Their
``threadgroup_barrier`` has the device scope, and a message passing test in compute had no
stale read on M5. M3 and M4 keep it for them, as they were not tested without it.

| Log:
| 2026-08-26: Workaround implemented
| 2026-12-26: Left out for barriers of a workgroup from M5 on

KK_WORKAROUND_17
----------------
| macOS version: 26.x
| Metal ticket: Not reported
| Metal ticket status:
| CTS test failure: ``dEQP-VK.spirv_assembly.instruction.compute.float_controls2.fp*.input_args.tanh_testedWithout_NotNaN_arg1_nan_arg2_one_res_nan_*``
| Comments:

Same issue as KK_WORKAROUND_14 but we need to add ``isNan`` to fix it.

No longer needed after KK_WORKAROUND_10 swapped the true value to be last.

| Log:
| 2026-08-10: Workaround implemented
| 2026-11-17: Disabled after WA10 rework

KK_WORKAROUND_16
----------------
| macOS version: 27.0 beta (26A5353q)
| Metal ticket: Not reported
| Metal ticket status:
| CTS test failure: ``dEQP-VK.robustness.robustness2.*.sampled_image.*``
| Comments:

On M5, if a texture read uses an OOB lod, the lod is clamped to a valid one
and the read returns data from that level rather than (0, 0, 0, 1). M1 to M4
chips do not behave like this. Based on workarounds in the HoneyKrisp driver,
we suspect that the Metal compiler is implementing a workaround on M1-M4
but not yet on M5.

| Log:
| 2026-07-24: Workaround implemented


KK_WORKAROUND_15
----------------
| macOS version: 27.0 beta (26A5353q)
| Metal ticket: Not reported
| Metal ticket status:
| CTS test failure: ``dEQP-VK.robustness.robustness2.bind.notemplate.rgba32*i.unroll.volatile.storage_buffer*.readonly.no_fmt_qual.len_16.samples_1.1d.comp``
| Comments:

Volatile and coherent device accesses are miscompiled by the MSL compiler.
Dropping coherent qualifier is enough to work around the compiler bug, and
having volatile only seems to be guarantee enough. This bug is only present
in macOS 27 with KK_WORKAROUND_6 disabled.

| Log:
| 2026-07-14: Workaround implemented

KK_WORKAROUND_14
----------------
| macOS version: 26.5, 27.0 beta 1
| Metal ticket status: Not reported
| CTS test failure: dEQP-VK.spirv_assembly.instruction.*.float_controls2.fp*
| Comments:

Metal compiler will fold "NAN * 0.0" to "0.0" and "0.0 < abs(NAN)" to "true"
even under blocks with pragma relaxed when the "0.0" value is constant even
if relaxed mode preserves NAN values. Work around this by forcing "safe"
which correctly handles the comparison.

| Log:
| 2026-07-10: Workaround implemented
| 2026-08-07: Modified workaround to use safe for the pragma instead of adding isNaN operations

KK_WORKAROUND_13
----------------
| macOS version: 26.5, 27.0 beta 1
| Metal ticket: FB23291220
| Metal ticket status: Waiting resolution
| CTS test failure: N/A
| Comments:

Metal 4 guarantees about index buffer out-of-bounds access are not true for
index buffers that are not 32-bit aligned, for example with 16-bit indices.
We need to handle them manually by unrolling.

KK_WORKAROUND_12
----------------
| macOS version: 26.x
| Metal ticket: N/A
| Metal ticket status: Resolved in macOS 27
| CTS test failure: ``dEQP-VK.robustness.bind_index_buffer2.*.oo_size``
| Comments:

macOS 26.x is missing some math when configuring the register for the index
buffer length in the Metal 4 draw paths. To avoid any unpredictable behavior,
just handle robustness ourselves.

KK_WORKAROUND_11
----------------
| macOS version: 26.5
| Metal ticket: FB22683138
| Metal ticket status: Resolved in macOS 27 beta 5
| CTS test failure: ``dEQP-VK.api.object_management.multithreaded_per_thread_device.merged_pipeline_cache``
| Comments:

If multiple MTL4Compiler instances are created and used concurrently, they may
corrupt the heap and crash the application. This has been verified
independently of KosmicKrisp and reported to Apple using a small demo
application which directly uses Metal.

The CTS test in question here creates an instance, physical device, and device
for each of multiple threads, and intentionally creates several pipelines in
each thread at the same time.

To work around this, maintain a table of devices to compilers, and use it to
ensure that each device only has one compiler instance to share. `MTLDevice`
instances are unique within the process, so no matter how many Vulkan devices
we create, the same GPU uses the same `MTLDevice`. Each `MTL4Compiler` instance
is still capable of performing concurrent compilation.

| Log:
| 2026-05-28: Workaround implemented
| 2026-08-10: Resolved in macOS 27 beta 5

KK_WORKAROUND_10
----------------
| macOS version: 26.4.1
| Metal ticket: Not reported
| Metal ticket status:
| CTS test failure: ``dEQP-VK.subgroups.arithmetic.compute.subgroupinclusive*_vec4``
| Comments:

See comment
https://gitlab.freedesktop.org/mesa/mesa/-/merge_requests/41186#note_3470793

In short, certain ``ior`` operations can be and will be turned into ``bcsel``
before reaching NIR to MSL. However, the MSL compiler seems to incorrectly
handle ``bcsel`` and the compiled shader misbehaves while the ``ior`` version
does not. This is worked around by adding a known true value to the conditional
of the ``bcsel``.

The known true value is placed after the condition to avoid an interaction with
KK_WORKAROUND_6 and KK_WORKAROUND_17 leading to compiler crashes in tests:
``dEQP-VK.robustness.image_robustness.*.notemplate.r*32f.unroll.nonvolatile.sampled_image.no_fmt_qual.img.samples_1.2d_array.frag``

| Log:
| 2026-05-14: Workaround implemented
| 2026-11-05: Workaround disabled on M3+
| 2026-11-17: Swapped conditional so that the true value is last

KK_WORKAROUND_9
---------------
| macOS version: 26.4.1, 27.3
| Metal ticket: FB26119372 (the release of a lock after the loop)
| Metal ticket status: Waiting resolution
| CTS test failure: ``dEQP-VK.reconvergence.maximal.compute.nesting*``
| Comments:

Metal seems to re-order the sole break case of a loop such that execution
reconverges earlier than expected.

From the above mentioned CTS test, consider the following, which is the
only code path that breaks within a loop:

.. code-block:: c

   if (subgroupElect()) {
      outputC.loc[gl_LocalInvocationIndex]++;
      outputB.b[(outLoc++)*invocationStride + gl_LocalInvocationIndex] =
         subgroupBallot(true);
      break;
   }

The test expects the ``subgroupBallot`` to yield just one bit set for the
thread picked by ``subgroupElect``; however, Metal returns the full 0xFFFFFFFF,
presumably because it re-ordered the operations to after the loop.

To work around this, we add a trivial, always-true runtime condition to the
break to ensure that the prior logic is not re-ordered.

Shaders without ``MaximallyReconverges`` need it as well when a subgroup
operation is in a block that only leads out of the loop. HLSL shaders loop over
the values of a wave this way, and vkd3d-proton does not ask for the execution
mode:

.. code-block:: c

   while (true) {
      if (value == subgroupBroadcastFirst(value)) {
         sum = subgroupAdd(value);
         break;
      }
   }

So does a loop that waits for a lock and releases it before it leaves. Metal can
run the release after the loop, when all threads of the SIMD-group have left it,
and those that wait for the lock never do:

.. code-block:: c

   while (true) {
      if (atomicCompSwap(lock, 0, 1) == 0) {
         value++;
         atomicExchange(lock, 0);
         break;
      }
   }

The loop can also wait with a coherent load or a load of threadgroup memory, as
for its turn in a ticket lock.
The condition cannot help a shader whose SPIR-V has the release after the loop
already, where vkd3d-proton's dxil-spirv moves it. Vertex functions and an
``OpKill`` after the release keep the plain way out.

Other breaks stay plain unless the shader has the execution mode, since Metal
cannot analyze a loop with the condition.

The condition has to be one that Metal cannot fold. It knows which bits of the
mask can be set, so a test that bit 63 is clear does not work.

Fragment shaders also test ``simd_is_helper_thread()``: where the mask has no
bits for helper threads, those would never leave the loop.

| Log:
| 2026-12-22: Applied without ``MaximallyReconverges`` as well, and to helpers
| 2026-12-24: Applied to stores in loops that wait with an atomic or a coherent
  load as well

KK_WORKAROUND_8
---------------
| macOS version: 26.4.1
| Metal ticket: FB22579201 (@squidbus)
| Metal ticket status: Resolved between macOS 26.5 and macOS 27 beta 5
| CTS test failure: N/A
| Comments:

Metal GPU capture uses ``currentAllocatedSize`` to create an internal buffer
over ``MTLHeap`` for the purpose of capturing its contents.

Suppose we have a heap whose size is under the memory page size. Under native
ARM execution, both the heap ``size`` and ``currentAllocatedSize`` will be
aligned up to 16K. However, it has been observed that under Rosetta 2, ``size``
will be aligned up to 4K but ``currentAllocatedSize`` will still be aligned up
to 16K.

These two in combination mean that, when GPU capture attempts to create buffers
for these small heaps, it will fail, as ``currentAllocatedSize`` is larger than
the heap ``size``. This will cause Metal validation layer errors if they are
enabled, and attempting to take a GPU capture will crash the application.

This workaround ensures that under Rosetta 2, heap sizes will be aligned to a
minimum of 16K, prevening this scenario from occurring.

| Log:
| 2026-04-27: Workaround implemented
| 2026-08-10: Confirmed fixed as of macOS 27 beta 5

KK_WORKAROUND_7
---------------
| macOS version: 26.0.1
| Metal ticket: Not reported
| Metal ticket status:
| CTS test failure: ``dEQP-VK.renderpasses.renderpass2.depth_stencil_resolve.image_2d_*testing_stencil_samplemask``
| Comments:

Metal seems to ignore sample_mask out for cases for the stencil attachment
where we have no color attachments, a multisample depth_stencil attachment
with at least 2 samples and a fragment shader that only writes the depth and
a static sample_mask out.

My conclusion is that they may try to prematurely optimize by doing early
fragment testing disregarding completely the sample_mask out and applying
the value to all stencil samples.

The failing tests do something along the lines of, start render pass with
depth_stencil cleared to 0.0f and 0 respectively, if depth test passes set
stencil to 1. Sample mask out is 1 (first sample). Draw framebuffer size square
with 0.5f depth. End render pass storing values. Start render pass loading the
previous output but if depth passes stencil will be set to 255. Sample mask out
is 2 (second sample). Draw framebuffer size square with 0.5f depth.

In a similar fashion to 2 workarounds below this one, we do a conditional
discard at the end discarding fragments not covered by the coverage_mask.

With ``[[early_fragment_tests]]`` Metal follows the sample_mask out, but not in a
function that can discard, nor on a target with one sample: the color of samples
that are not in the mask is stored then. Seen on M5 Max with macOS 27.3.1 and 1,
2, 4 and 8 samples. So the discard at the end is also there for these functions.
There it tests the mask that the shader writes as well.

| Log:
| 2026-02-05: Workaround implemented
| 2026-12-31: Also for functions with early fragment tests and a discard
| 2026-12-31: Also for the shader's own mask, and at one sample

KK_WORKAROUND_6
---------------
| macOS version: 26.0.1
| Metal ticket: Not reported
| Metal ticket status:
| CTS test failure: ``dEQP-VK.spirv_assembly.instruction.*.float16.opcompositeinsert.*``
| Comments:

Metal does not respect its own Memory Coherency Model (MSL spec 4.8). From
the spec:
``By default, memory in the device address space has threadgroup coherence.``

If we have a single thread compute dispatch so that we do (simplified version):

.. code-block:: c

   for (...) {
      value = ssbo_data[0]; // ssbo_data is a device buffer
      ...
      ssbo_data[0] = new_value;
   }

``ssbo_data[0]`` will not correctly store/load the values so the value
written in iteration 0, will not be available in iteration 1. The workaround
to this issue is marking the device memory pointer through which the memory
is accessed as coherent so that the value is stored and loaded correctly.
Hopefully this does not affect performance much.

| Log:
| 2025-12-08: Workaround implemented and reported to Apple
| 2026-06-22: Fixed in macOS 27 Beta (Build 26A5353q)

KK_WORKAROUND_5
---------------
| macOS version: 26.0.1
| Metal ticket: Not reported
| Metal ticket status:
| CTS test failure: ``dEQP-VK.fragment_operations.early_fragment.discard_no_early_fragment_tests_depth``
| Comments:

Fragment shaders that have side effects (like writing to a buffer) will be
prematurely discarded if there is a ``discard_fragment`` that will always
execute. To work around this, we just make the discard "optional" by moving
it inside a run time conditional that will always be true (such as is the
fragment a helper?). This tricks the MSL compiler into not optimizing it into
a premature discard.

| Log:
| 2025-12-01: Workaround implemented
| 2026-06-22: Fixed in macOS 27 Beta (Build 26A5353q)

KK_WORKAROUND_4
---------------
| macOS version: 26.0.1
| Metal ticket: FB21124215 (@aitor)
| Metal ticket status: Waiting resolution
| CTS test failure: ``dEQP-VK.draw.renderpass.shader_invocation.helper_invocation*`` and few others
| Comments:

``simd_is_helper_thread()`` will always return true if the shader was started
as a non-helper thread, even after ``discard_fragment()`` is called. The
workaround is to have a variable tracking this state and update it when the
fragment is discarded. This issue is present in M1 and M2 chips.

With more than one sample it is still present on macOS 27.3.1 with an M5 Max,
and Metal keeps what a fragment writes to memory after its discard, so the
workaround stays on there. Not for a shader with a loop that may wait for what
the fragment itself writes, which could then never end.

| Log:
| 2025-11-22: Workaround implemented and reported to Apple
| 2026-06-22: Fixed in macOS 27 Beta (Build 26A5353q)

KK_WORKAROUND_3
---------------
| macOS version: 15.4.x
| Metal ticket: FB20113490 (@aitor)
| Metal ticket status: Waiting resolution
| CTS test failure: ``dEQP-VK.subgroups.ballot_other.*.subgroupballotfindlsb``, ``dEQP-VK.subgroups.arithmetic.graphics.*``, ``dEQP-VK.subgroups.shader_quad_control.divergent_condition``
| Comments:

``simd_ballot`` within a conditional block does not seem to behave as
documented in the MSL specification. For example, the following code blocks
misbehave:

.. code-block:: c

   bool execute = (gl_SubGroupInvocation & 1u) != 0u;
   if (execute)
      temp = simd_ballot(true); /* <- This may return all active threads... */
   else
      temp = 2u;

.. code-block:: c

   if (simd_is_first())
      temp = 3u;
   else
      temp = simd_ballot(true); /* <- This will return all active threads... */

This appears to also apply to ``quad_any`` and ``quad_all``, and likely the
``simd`` equivalents as well.

The way to fix this is to use ``simd_or`` instead:

.. code-block:: c

   bool execute = (gl_SubGroupInvocation & 1u) != 0u;
   if (execute)
      temp = simd_or(1 << gl_SubGroupInvocation);
   else
      temp = 2u;

Alternatively, the conditional can be changed to include ``simd_ballot(true)``:

.. code-block:: c

   bool execute = (gl_SubGroupInvocation & 1u) != 0u;
   if (execute && (ulong)simd_ballot(true))
      temp = simd_ballot(true);
   else
      temp = 2u;


| Log:
| 2025-09-09: Workaround implemented and reported to Apple
| 2026-04-28: Workaround updated to expand to all ballot/vote ops.
| 2026-06-22: Fixed in macOS 27 Beta (Build 26A5353q)

KK_WORKAROUND_2
---------------
| macOS version: 15.4.x
| Metal ticket: FB21065475 (@aitor)
| Metal ticket status: Waiting resolution
| CTS test crash: ``dEQP-VK.graphicsfuzz.cov-nested-loops-never-change-array-element-one`` and ``dEQP-VK.graphicsfuzz.disc-and-add-in-func-in-loop``
| Comments:

We need to loop to infinite since MSL compiler crashes if we have something
like (simplified version):

.. code-block:: c

   while (true) {
      if (some_conditional) {
         break_loop = true;
      } else {
         break_loop = false;
      }
      if (break_loop) {
         break;
      }
   }

The issue I believe is that ``some_conditional`` wouldn't change the value no
matter in which iteration we are (something like fetching the same value from
a buffer) and the MSL compiler doesn't seem to like that much to the point it
crashes.

The implemented solution is to change the ``while(true)`` loop with
``for (uint64_t no_crash = 0u; no_crash < UINT64_MAX; ++no_crash)``, which
tricks the MSL compiler into believing we are not doing an infinite loop
(wink wink).

For M5, this workaround is needed in macOS 27 to avoid the compiler going
into an infinite loop for ``dEQP-VK.reconvergence.maximal.compute.nesting3.0.32``,
``3.2.12`` and ``6.1.3``.

| Log:
| 2025-09-08: Workaround implemented
| 2026-06-22: Fixed in macOS 27 Beta (Build 26A5353q)
| 2026-08-06: Renabled for M5 macOs 27 Beta (26A5388g)

KK_WORKAROUND_1
---------------
| macOS version: 15.4.x
| Metal ticket: FB17604106 (@aitor)
| Metal ticket status: [Untested] Fixed in macOS 26 Beta (25A5279m)
| CTS test crash: ``dEQP-VK.glsl.indexing.tmp_array.vec3_dynamic_loop_write_dynamic_loop_read_fragment``
| Comments:

Uninitialized local scratch variable causes the MSL compiler to crash.
Initialize scratch to avoid issue.

| Log:
| 2025-05-14: Workaround implemented and reported to Apple
| 2025-06-14: Apple reported back saying it is now fixed in macOS 26 Beta (Build 25A5279m)
| 2026-12-19: Scratch is now zero-initialized on every system, so the workaround is gone: reading uninitialized scratch is undefined behavior in MSL, and the Metal compiler of macOS 27.0.1 can drop the exits of bounded loops that compare against it (mesa#16923)



