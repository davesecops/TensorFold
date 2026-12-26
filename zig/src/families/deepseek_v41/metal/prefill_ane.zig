//! Per-die ANE requests for the native DeepSeek shared expert.
const std = @import("std");
const mtl = @import("metal");
const objc = mtl.objc;
const Id = objc.Id;
const qos: u32 = 21;
pub const Surface = mtl.ane.Surface;
pub const Blob = mtl.ane.Blob;
pub const available = mtl.ane.available;

fn number(v: u64) Id {
    return objc.msg(Id, objc.class("NSNumber"), "numberWithUnsignedLongLong:", .{v});
}

fn dictionary(keys: []const Id, values: []const Id) Id {
    return objc.msg(Id, objc.class("NSDictionary"), "dictionaryWithObjects:forKeys:count:", .{ values.ptr, keys.ptr, keys.len });
}

fn array(items: []const Id) Id {
    return objc.msg(Id, objc.class("NSArray"), "arrayWithObjects:count:", .{ items.ptr, items.len });
}

/// MIL for one DeepSeek-V4.1 clamped SwiGLU MLP slice: clip(g, -32, limit), clip(u, -limit, limit), silu(g) * u, W2.
pub fn mlpSliceClamped(a: std.mem.Allocator, h: usize, c: usize, s: usize, w1: usize, w2: usize, limit: f32) ![]u8 {
    return std.fmt.allocPrint(a,
        \\program(1.3)
        \\[buildInfo = dict<string, string>({{{{"coremlc-component-MIL", "3510.2.1"}}, {{"coremlc-version", "3505.4.1"}}}})]
        \\{{
        \\  func main<ios18>(tensor<fp16, [1, {[h]d}, 1, {[s]d}]> x) {{
        \\    tensor<fp16, [{[c2]d}, {[h]d}, 1, 1]> w1 = const()[name=string("w1"), val=tensor<fp16, [{[c2]d}, {[h]d}, 1, 1]>(BLOBFILE(path=string("@model_path/weights/weight.bin"), offset=uint64({[w1]d})))];
        \\    tensor<fp16, [{[h]d}, {[c]d}, 1, 1]> w2 = const()[name=string("w2"), val=tensor<fp16, [{[h]d}, {[c]d}, 1, 1]>(BLOBFILE(path=string("@model_path/weights/weight.bin"), offset=uint64({[w2]d})))];
        \\    string pt = const()[name=string("pt"), val=string("valid")];
        \\    tensor<int32, [2]> st = const()[name=string("st"), val=tensor<int32, [2]>([1,1])];
        \\    tensor<int32, [4]> pd = const()[name=string("pd"), val=tensor<int32, [4]>([0,0,0,0])];
        \\    tensor<int32, [2]> dl = const()[name=string("dl"), val=tensor<int32, [2]>([1,1])];
        \\    int32 gr = const()[name=string("gr"), val=int32(1)];
        \\    tensor<fp16, [1, {[c2]d}, 1, {[s]d}]> gu = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=w1, x=x)[name=string("gu")];
        \\    tensor<int32, [4]> b0 = const()[name=string("b0"), val=tensor<int32, [4]>([0,0,0,0])];
        \\    tensor<int32, [4]> e0 = const()[name=string("e0"), val=tensor<int32, [4]>([1,{[c]d},1,{[s]d}])];
        \\    tensor<int32, [4]> b1 = const()[name=string("b1"), val=tensor<int32, [4]>([0,{[c]d},0,0])];
        \\    tensor<int32, [4]> e1 = const()[name=string("e1"), val=tensor<int32, [4]>([1,{[c2]d},1,{[s]d}])];
        \\    tensor<fp16, [1, {[c]d}, 1, {[s]d}]> g0 = slice_by_index(x=gu, begin=b0, end=e0)[name=string("g0")];
        \\    tensor<fp16, [1, {[c]d}, 1, {[s]d}]> u0 = slice_by_index(x=gu, begin=b1, end=e1)[name=string("u0")];
        \\    fp16 lo_g = const()[name=string("lo_g"), val=fp16(-32.0)];
        \\    fp16 lo_u = const()[name=string("lo_u"), val=fp16({[nlim]:.4})];
        \\    fp16 hi_l = const()[name=string("hi_l"), val=fp16({[lim]:.4})];
        \\    tensor<fp16, [1, {[c]d}, 1, {[s]d}]> g = clip(alpha=lo_g, beta=hi_l, x=g0)[name=string("g")];
        \\    tensor<fp16, [1, {[c]d}, 1, {[s]d}]> u = clip(alpha=lo_u, beta=hi_l, x=u0)[name=string("u")];
        \\    tensor<fp16, [1, {[c]d}, 1, {[s]d}]> sg = silu(x=g)[name=string("sg")];
        \\    tensor<fp16, [1, {[c]d}, 1, {[s]d}]> hh = mul(x=sg, y=u)[name=string("hh")];
        \\    tensor<fp16, [1, {[h]d}, 1, {[s]d}]> y = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=w2, x=hh)[name=string("y")];
        \\  }} -> (y);
        \\}}
        \\
    , .{ .h = h, .s = s, .c = c, .c2 = 2 * c, .w1 = w1, .w2 = w2, .lim = limit, .nlim = -limit });
}

fn instanceOptions(ane_instance: u32) Id {
    if (ane_instance == 0) return dictionary(&.{}, &.{});
    const k1 = objc.string("kANEFProcedureVariantHint");
    defer objc.release(k1);
    const k2 = objc.string("kANEFAneInstanceHint");
    defer objc.release(k2);
    return dictionary(&.{ k1, k2 }, &.{ number(1), number(ane_instance) });
}

/// A compiled, loaded program.
pub const Program = struct {
    model: Id,
    eval_opts: Id,

    /// Loads `mil` pinned to a specific ANE die (`1` or `2` on Ultra dual-die Macs, `0` for default).
    pub fn initAt(mil: []const u8, weights: []const u8, ane_instance: u32) !Program {
        if (!available()) return error.NoNeuralEngine;
        const pool = objc.Pool.push();
        defer pool.pop();
        const text = objc.msg(Id, objc.class("NSData"), "dataWithBytes:length:", .{ mil.ptr, mil.len });
        const data = objc.msg(Id, objc.class("NSData"), "dataWithBytes:length:", .{ weights.ptr, weights.len });
        const key_offset = objc.string("offset");
        defer objc.release(key_offset);
        const key_data = objc.string("data");
        defer objc.release(key_data);
        const path = objc.string("@model_path/weights/weight.bin");
        defer objc.release(path);
        const files = dictionary(&.{path}, &.{dictionary(&.{ key_offset, key_data }, &.{ number(0), data })});
        const desc = objc.msg(?Id, objc.class("_ANEInMemoryModelDescriptor"), "modelWithMILText:weights:optionsPlist:", .{ text, files, @as(?Id, null) }) orelse return error.Compile;
        const model = objc.msg(?Id, objc.class("_ANEInMemoryModel"), "inMemoryModelWithDescriptor:", .{desc}) orelse return error.Compile;
        const dir = objc.msg(Id, model, "localModelPath", .{});
        const fm = objc.msg(Id, objc.class("NSFileManager"), "defaultManager", .{});
        defer _ = objc.msg(bool, fm, "removeItemAtPath:error:", .{ dir, @as(?*?Id, null) });
        const opts = instanceOptions(ane_instance);
        var err: ?Id = null;
        if (!objc.msg(bool, model, "compiledModelExists", .{})) {
            const names = [_]Id{ objc.string("weights"), objc.string("model.mil"), objc.string("weights/weight.bin") };
            defer for (names) |n| objc.release(n);
            _ = objc.msg(bool, fm, "createDirectoryAtPath:withIntermediateDirectories:attributes:error:", .{ objc.msg(Id, dir, "stringByAppendingPathComponent:", .{names[0]}), true, @as(?Id, null), @as(?*?Id, null) });
            if (!objc.msg(bool, text, "writeToFile:atomically:", .{ objc.msg(Id, dir, "stringByAppendingPathComponent:", .{names[1]}), false })) return error.Compile;
            if (!objc.msg(bool, data, "writeToFile:atomically:", .{ objc.msg(Id, dir, "stringByAppendingPathComponent:", .{names[2]}), false })) return error.Compile;
            if (!objc.msg(bool, model, "compileWithQoS:options:error:", .{ qos, opts, &err })) {
                std.log.err("ANE compile: {s}", .{objc.errorText(err)});
                return error.Compile;
            }
        }
        if (!objc.msg(bool, model, "loadWithQoS:options:error:", .{ qos, opts, &err })) {
            std.log.err("ANE load: {s}", .{objc.errorText(err)});
            return error.Load;
        }
        return .{ .model = objc.retain(model), .eval_opts = objc.retain(opts) };
    }

    pub fn deinit(p: Program) void {
        var err: ?Id = null;
        _ = objc.msg(bool, p.model, "unloadWithQoS:error:", .{ qos, &err });
        objc.release(p.eval_opts);
        objc.release(p.model);
    }

    /// A reusable request reading `input` and writing `output`.
    pub fn request(p: Program, input: Surface, output: Surface) !Request {
        const pool = objc.Pool.push();
        defer pool.pop();
        const zero = number(0);
        const req = objc.msg(?Id, objc.class("_ANERequest"), "requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:", .{ array(&.{input.object}), array(&.{zero}), array(&.{output.object}), array(&.{zero}), @as(?Id, null), @as(?Id, null), zero }) orelse return error.Request;
        return .{ .model = p.model, .eval_opts = p.eval_opts, .id = objc.retain(req) };
    }
};

pub const Request = struct {
    model: Id,
    eval_opts: Id,
    id: Id,

    /// Runs the program once and returns when the Neural Engine has written the output.
    pub fn run(r: Request) !void {
        const pool = objc.Pool.push();
        defer pool.pop();
        var err: ?Id = null;
        if (!objc.msg(bool, r.model, "evaluateWithQoS:options:request:error:", .{ qos, r.eval_opts, r.id, &err })) {
            std.log.err("ANE evaluate: {s}", .{objc.errorText(err)});
            return error.Evaluate;
        }
    }

    pub fn deinit(r: Request) void {
        objc.release(r.id);
    }
};
