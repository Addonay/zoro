//! `zoro.gpu.Arena` — a bump-pointer slab allocator for Vulkan buffers.
//!
//! Shows: `GpuArena.init`, `allocFloats` / `allocU32` sub-allocations, upload/download
//! round-trips through `GpuSlice`, explicit out-of-memory handling, and `reset()` reuse
//! (the arena never re-allocates the backing `VkBuffer`; it only rewinds its cursor).
//! Skips cleanly when no Vulkan compute device is present.

const std = @import("std");
const zoro = @import("zoro");

pub fn main(init: std.process.Init) !void {
    var out_buf: [4096]u8 = undefined;
    var w = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &w.interface;

    const ctx = zoro.Context.create(init.gpa, .{ .device = .gpu, .seed = 42 }) catch |err| {
        try out.print("Vulkan GPU unavailable ({s}) - skipping\n", .{@errorName(err)});
        try out.flush();
        return;
    };
    defer ctx.destroy();

    try out.print("device: {s}\n", .{ctx.deviceName()});

    // A 64 KiB slab. Every allocation is 256-byte aligned inside this one VkBuffer.
    const arena_bytes = 64 * 1024;
    var arena = try zoro.gpu.Arena.init(ctx, arena_bytes, .compute);
    defer arena.deinit();
    try out.print("arena: {d} bytes ({d} floats max)\n", .{ arena_bytes, arena_bytes / @sizeOf(f32) });

    // ------------------------------------------------------------------
    // 1) float round-trip through a GpuSlice
    // ------------------------------------------------------------------
    const a = try arena.allocFloats(6);
    a.upload(&[_]f32{ 1.5, -2.25, 3.0, 0.5, -0.75, 4.25 });
    var a_back: [6]f32 = undefined;
    a.download(&a_back);
    try out.print("floats @off {d}: ", .{a.byte_offset});
    for (a_back, 0..) |v, i| {
        if (i != 0) try out.print(", ", .{});
        try out.print("{d:.2}", .{v});
    }
    try out.print("\n", .{});

    // ------------------------------------------------------------------
    // 2) u32 (label / token id) round-trip. allocU32 sizes the slice as count * 4 bytes,
    //    and uploadU32 writes raw u32 bits into the mapped host-visible memory.
    // ------------------------------------------------------------------
    const labels = try arena.allocU32(4);
    labels.uploadU32(&[_]u32{ 7, 0, 3, 12 });

    // The mapped memory is shared with the host, so a u32 view is valid after the upload.
    const label_view: []const u32 = @as([*]const u32, @ptrCast(labels.mapped))[0..4];
    try out.print("u32s   @off {d}: {d}, {d}, {d}, {d}\n", .{
        labels.byte_offset, label_view[0], label_view[1], label_view[2], label_view[3],
    });

    // ------------------------------------------------------------------
    // 3) Overwrite through the GpuSlice API and read it back again.
    // ------------------------------------------------------------------
    a.upload(&[_]f32{ -1.0, -1.0, -1.0, -1.0, -1.0, -1.0 });
    var overwritten: [6]f32 = undefined;
    a.download(&overwritten);
    try out.print("overwrite: first={d:.1} last={d:.1}\n", .{ overwritten[0], overwritten[5] });

    // ------------------------------------------------------------------
    // 4) reset() rewinds the cursor, so the same memory is handed out again.
    // ------------------------------------------------------------------
    const before_off = a.byte_offset;
    arena.reset();
    const a_again = try arena.allocFloats(6);
    try out.print("reset: offset {d} -> {d} ({s})\n", .{
        before_off,                                                             a_again.byte_offset,
        if (a_again.byte_offset == before_off) "reused same slot" else "moved",
    });

    // ------------------------------------------------------------------
    // 5) Capacity limits are explicit: an oversized request fails cleanly.
    // ------------------------------------------------------------------
    if (arena.allocFloats(1_000_000)) |_| {
        try out.print("unexpected: 1M float allocation succeeded\n", .{});
    } else |err| {
        try out.print("capacity guard: 1M floats rejected with {s}\n", .{@errorName(err)});
    }

    // The arena is still usable after a failed allocation (the cursor is unchanged).
    const tail = try arena.allocFloats(2);
    tail.upload(&[_]f32{ 42.0, 43.0 });
    var tail_back: [2]f32 = undefined;
    tail.download(&tail_back);
    try out.print("after failure: tail @off {d} = [{d:.1}, {d:.1}]\n", .{
        tail.byte_offset, tail_back[0], tail_back[1],
    });
    try out.flush();
}
