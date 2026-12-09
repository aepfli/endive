package run.endive.redline.experimental.runner.jffi.internal;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import org.junit.jupiter.api.Test;
import run.endive.corpus.CorpusResources;
import run.endive.redline.experimental.api.NativeCode;
import run.endive.redline.experimental.api.internal.RedlineTarget;
import run.endive.redline.experimental.compiler.internal.NativeCompiler;
import run.endive.redline.experimental.runner.jffi.JffiNativeMachineFactory;
import run.endive.runtime.HostFunction;
import run.endive.runtime.ImportValues;
import run.endive.runtime.Instance;
import run.endive.wasm.Parser;
import run.endive.wasm.WasmModule;
import run.endive.wasm.types.FunctionType;
import run.endive.wasm.types.ValType;
import run.endive.wasm.types.Value;

/**
 * Instances linked from one {@link NativeCode} share one executable copy of it, and the
 * import stubs in that copy find the calling instance through its context. Each instance
 * must still reach its own host functions.
 */
public class SharedCodeTest {

    private static final WasmModule MODULE =
            Parser.parse(CorpusResources.getResource("compiled/host-import-roundtrip.wat.wasm"));

    private static NativeCode compile() {
        return NativeCompiler.compile(RedlineTarget.detectHost().orElseThrow().triple(), MODULE);
    }

    @Test
    public void instancesOfOneCodeShareOneMapping() {
        var code = compile();
        long before = JffiSharedCode.mapped();
        try (var a = build(code, 1);
                var b = build(code, 2);
                var c = build(code, 3)) {
            assertEquals(1, JffiSharedCode.mapped() - before, "three instances, one mapping");
            assertEquals(21, sum(a));
            assertEquals(22, sum(b));
            assertEquals(23, sum(c));
        }
    }

    @Test
    public void differentCodeIsNotShared() {
        long before = JffiSharedCode.mapped();
        try (var a = build(compile(), 1);
                var b = build(compile(), 2)) {
            assertEquals(2, JffiSharedCode.mapped() - before);
            assertEquals(21, sum(a));
            assertEquals(22, sum(b));
        }
    }

    @Test
    public void eachInstanceReachesItsOwnHostFunctions() {
        var code = compile();
        try (var a = build(code, 100);
                var b = build(code, 200)) {
            for (int i = 0; i < 100; i++) {
                assertEquals(120, sum(a));
                assertEquals(220, sum(b));
            }
            // and the other marshalled results, through the same shared stubs
            assertEquals(1.5f, Value.longToFloat(a.export("callRetF32").apply()[0]));
            assertEquals(2.5d, Value.longToDouble(b.export("callRetF64").apply()[0]));
            assertEquals(1, (int) b.export("callTakeI32").apply()[0]);
        }
    }

    @Test
    public void instancesCallTheirOwnHostFunctionsConcurrently() throws Exception {
        var code = compile();
        int n = 8;
        var instances = new ArrayList<Instance>();
        ExecutorService pool = Executors.newFixedThreadPool(n);
        try {
            for (int k = 0; k < n; k++) {
                instances.add(build(code, k * 1000));
            }
            var results = new ArrayList<Future<Boolean>>();
            for (int k = 0; k < n; k++) {
                var instance = instances.get(k);
                long expected = k * 1000L + 20;
                results.add(
                        pool.submit(
                                () -> {
                                    for (int i = 0; i < 2000; i++) {
                                        if (sum(instance) != expected) {
                                            return false;
                                        }
                                    }
                                    return true;
                                }));
            }
            for (var r : results) {
                assertEquals(true, r.get(), "an instance reached another one's host function");
            }
        } finally {
            pool.shutdownNow();
            instances.forEach(Instance::close);
        }
    }

    @Test
    public void codeOutlivesTheInstancesThatAreGone() throws Exception {
        var code = compile();
        var survivor = build(code, 7);
        for (int i = 0; i < 20; i++) {
            try (var gone = build(code, i)) {
                assertEquals(i + 20, sum(gone));
            }
        }
        for (int i = 0; i < 5; i++) {
            System.gc();
            Thread.sleep(10);
            assertEquals(27, sum(survivor));
        }
        survivor.close();
    }

    private static long sum(Instance instance) {
        return instance.export("callRetPairSum").apply()[0];
    }

    // retPair returns (first, 20): the instance's own value
    private static Instance build(NativeCode code, int first) {
        var imports =
                ImportValues.builder()
                        .addFunction(
                                new HostFunction(
                                        "host",
                                        "retF32",
                                        FunctionType.of(List.of(), List.of(ValType.F32)),
                                        (inst, args) -> new long[] {Value.floatToLong(1.5f)}),
                                new HostFunction(
                                        "host",
                                        "retF64",
                                        FunctionType.of(List.of(), List.of(ValType.F64)),
                                        (inst, args) -> new long[] {Value.doubleToLong(2.5d)}),
                                new HostFunction(
                                        "host",
                                        "takeI32",
                                        FunctionType.of(List.of(ValType.I32), List.of(ValType.I32)),
                                        (inst, args) -> new long[] {args[0] == -1L ? 1 : 0}),
                                new HostFunction(
                                        "host",
                                        "retPair",
                                        FunctionType.of(
                                                List.of(), List.of(ValType.I32, ValType.I32)),
                                        (inst, args) -> new long[] {first, 20}))
                        .build();
        return JffiNativeMachineFactory.builder(MODULE)
                .withImportValues(imports)
                .withPrecompiledCode(code)
                .build();
    }
}
