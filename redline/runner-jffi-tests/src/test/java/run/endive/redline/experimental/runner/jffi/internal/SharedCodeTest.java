package run.endive.redline.experimental.runner.jffi.internal;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.lang.ref.WeakReference;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.BooleanSupplier;
import java.util.function.IntSupplier;
import org.junit.jupiter.api.Test;
import run.endive.corpus.CorpusResources;
import run.endive.redline.experimental.api.NativeCode;
import run.endive.redline.experimental.api.internal.RedlineTarget;
import run.endive.redline.experimental.compiler.internal.NativeCompiler;
import run.endive.redline.experimental.runner.jffi.JffiNativeMachineFactory;
import run.endive.runtime.HostFunction;
import run.endive.runtime.ImportTable;
import run.endive.runtime.ImportValues;
import run.endive.runtime.Instance;
import run.endive.runtime.TableInstance;
import run.endive.wasm.Parser;
import run.endive.wasm.WasmEngineException;
import run.endive.wasm.WasmModule;
import run.endive.wasm.types.FunctionType;
import run.endive.wasm.types.Table;
import run.endive.wasm.types.TableLimits;
import run.endive.wasm.types.ValType;
import run.endive.wasm.types.Value;

/**
 * Instances linked from one {@link NativeCode} share one executable copy of it, and the
 * import stubs in that copy find the calling instance through its context. Each instance
 * must still reach its own host functions, however it is called.
 */
public class SharedCodeTest {

    private static final WasmModule ROUNDTRIP =
            Parser.parse(CorpusResources.getResource("compiled/host-import-roundtrip.wat.wasm"));
    private static final WasmModule SHARED_TABLE =
            Parser.parse(CorpusResources.getResource("compiled/shared-code-table.wat.wasm"));

    private static NativeCode compile(WasmModule module) {
        return NativeCompiler.compile(RedlineTarget.detectHost().orElseThrow().triple(), module);
    }

    @Test
    public void instancesOfOneCodeShareOneMapping() {
        var code = compile(ROUNDTRIP);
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
        try (var a = build(compile(ROUNDTRIP), 1);
                var b = build(compile(ROUNDTRIP), 2)) {
            assertEquals(2, JffiSharedCode.mapped() - before);
            assertEquals(21, sum(a));
            assertEquals(22, sum(b));
        }
    }

    @Test
    public void codeIsNotSharedWithAModuleWhoseImportsHaveOtherTypes() {
        var code = compile(SHARED_TABLE);
        var other =
                Parser.parse(
                        CorpusResources.getResource("compiled/shared-code-table-i64.wat.wasm"));
        try (var first = buildShared(code, table(), () -> 1)) {
            var imports =
                    ImportValues.builder()
                            .addFunction(
                                    new HostFunction(
                                            "host",
                                            "id",
                                            FunctionType.of(List.of(), List.of(ValType.I64)),
                                            (inst, args) -> new long[] {1}))
                            .addTable(new ImportTable("env", "t", table()))
                            .build();
            // the stubs in the mapping take the first module's types, which this one's differ from
            var thrown =
                    assertThrows(
                            WasmEngineException.class,
                            () ->
                                    JffiNativeMachineFactory.builder(other)
                                            .withImportValues(imports)
                                            .withPrecompiledCode(code)
                                            .build());
            assertTrue(thrown.getMessage().contains("other types"), thrown.getMessage());
            assertEquals(1, callHost(first), "the first instance is not affected");
        }
    }

    @Test
    public void eachInstanceReachesItsOwnHostFunctions() {
        var code = compile(ROUNDTRIP);
        try (var a = build(code, 1);
                var b = build(code, 2)) {
            for (int i = 0; i < 100; i++) {
                for (var instance : List.of(a, b)) {
                    int k = instance == a ? 1 : 2;
                    assertEquals(k + 20, sum(instance));
                    assertEquals(
                            k + 0.5f, Value.longToFloat(instance.export("callRetF32").apply()[0]));
                    assertEquals(
                            k + 0.25d,
                            Value.longToDouble(instance.export("callRetF64").apply()[0]));
                    // the host is handed -1, and answers with its instance's value
                    assertEquals(k, (int) instance.export("callTakeI32").apply()[0]);
                }
            }
        }
    }

    @Test
    public void instancesOfOneCodeShareATable() {
        var code = compile(SHARED_TABLE);
        var table = table();
        try (var a = buildShared(code, table, () -> 1);
                var b = buildShared(code, table, () -> 2)) {
            // each puts its own defined function and its own import in the table
            a.export("put").apply(0);
            b.export("put").apply(1);
            a.export("putImport").apply(2);
            b.export("putImport").apply(3);
            int[] owner = {1, 2, 1, 2};
            for (int slot = 0; slot < 4; slot++) {
                assertEquals(owner[slot], ci(a, slot), "a calling slot " + slot);
                assertEquals(owner[slot], ci(b, slot), "b calling slot " + slot);
            }

            // a host function that calls back into the others, through the same stubs
            try (var c =
                    buildShared(
                            code, table(), () -> ci(a, 1) * 10 + ci(b, 0) + callHost(a) * 100)) {
                assertEquals(121, callHost(c));
                c.export("putImport").apply(0);
                assertEquals(121, ci(c, 0), "through its own import, from its own table");
            }
        }
    }

    @Test
    public void instancesCallTheirOwnHostFunctionsConcurrently() throws Exception {
        var code = compile(ROUNDTRIP);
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
                assertTrue(r.get(), "an instance reached another one's host function");
            }
        } finally {
            pool.shutdownNow();
            instances.forEach(Instance::close);
        }
    }

    @Test
    public void instancesComeAndGoWhileCollectionsRun() throws Exception {
        // several codes and few threads, so each code's instances often all die between
        // collections and its mapping is released and made again
        int threads = 3;
        var codes = new ArrayList<NativeCode>();
        for (int c = 0; c < 6; c++) {
            codes.add(compile(SHARED_TABLE));
        }
        long before = JffiSharedCode.mapped();
        var stop = new AtomicBoolean();
        var collector =
                new Thread(
                        () -> {
                            while (!stop.get()) {
                                System.gc();
                                try {
                                    Thread.sleep(2);
                                } catch (InterruptedException e) {
                                    return;
                                }
                            }
                        });
        collector.setDaemon(true);
        collector.start();
        var wrong = new AtomicInteger();
        ExecutorService pool = Executors.newFixedThreadPool(threads);
        try {
            var done = new ArrayList<Future<?>>();
            for (int t = 0; t < threads; t++) {
                int base = t * 100_000;
                done.add(
                        pool.submit(
                                () -> {
                                    for (int r = 0; r < 600; r++) {
                                        int v = base + r;
                                        var code = codes.get(r % codes.size());
                                        // dropped without close, so collections free them
                                        var instance = buildShared(code, table(), () -> v);
                                        instance.export("putImport").apply(0);
                                        instance.export("put").apply(1);
                                        if (callHost(instance) != v
                                                || ci(instance, 0) != v
                                                || ci(instance, 1) != v) {
                                            wrong.incrementAndGet();
                                        }
                                    }
                                }));
            }
            for (var f : done) {
                f.get();
            }
        } finally {
            stop.set(true);
            pool.shutdownNow();
        }
        assertEquals(0, wrong.get(), "a call reached another instance's host function");
        assertTrue(
                JffiSharedCode.mapped() - before > codes.size(),
                "no mapping was ever released and made again");
    }

    @Test
    public void aHostExceptionReachesOnlyItsOwnCaller() {
        var code = compile(SHARED_TABLE);
        var table = table();
        try (var failing =
                        buildShared(
                                code,
                                table,
                                () -> {
                                    throw new IllegalStateException("from the failing host");
                                });
                var fine = buildShared(code, table, () -> 2)) {
            var thrown = assertThrows(IllegalStateException.class, () -> callHost(failing));
            assertEquals("from the failing host", thrown.getMessage());
            assertEquals(2, callHost(fine), "the other instance is not affected");

            // through the table: the owner's host throws, to whoever called
            failing.export("putImport").apply(0);
            fine.export("putImport").apply(1);
            assertThrows(IllegalStateException.class, () -> ci(fine, 0));
            assertEquals(2, ci(fine, 1));
            assertEquals(2, ci(failing, 1));
        }
    }

    @Test
    public void aReentrantCallFindsItsInstanceOffTheFastPath() {
        var code = compile(SHARED_TABLE);
        var aRef = new AtomicReference<Instance>();
        var bRef = new AtomicReference<Instance>();
        var aDepth = new AtomicInteger();
        var failInner = new AtomicBoolean();
        // a's host calls into b, whose host calls back into a. That inner call of a runs
        // under b's, so b is the machine running on the thread, and a's import must be found
        // through the fallback lookup
        IntSupplier aHost =
                () -> {
                    if (aDepth.incrementAndGet() > 1) {
                        aDepth.decrementAndGet();
                        if (failInner.get()) {
                            throw new IllegalStateException("from the inner call");
                        }
                        return 1;
                    }
                    try {
                        return callHost(bRef.get()) * 10;
                    } finally {
                        aDepth.decrementAndGet();
                    }
                };
        try (var a = buildShared(code, table(), aHost);
                var b = buildShared(code, table(), () -> callHost(aRef.get()) + 6)) {
            aRef.set(a);
            bRef.set(b);
            for (int i = 0; i < 1000; i++) {
                assertEquals(70, callHost(a), "a, b, then a again, round " + i);
            }
            failInner.set(true);
            var thrown = assertThrows(IllegalStateException.class, () -> callHost(a));
            assertEquals("from the inner call", thrown.getMessage());
            failInner.set(false);
            assertEquals(70, callHost(a), "and a still works after");
        }
    }

    @Test
    public void reentrantCallsFindTheirInstancesConcurrently() throws Exception {
        var code = compile(SHARED_TABLE);
        var stop = new AtomicBoolean();
        var collector =
                new Thread(
                        () -> {
                            while (!stop.get()) {
                                System.gc();
                                try {
                                    Thread.sleep(1);
                                } catch (InterruptedException e) {
                                    return;
                                }
                            }
                        });
        collector.setDaemon(true);
        collector.start();
        var wrong = new AtomicInteger();
        ExecutorService pool = Executors.newFixedThreadPool(4);
        try {
            var done = new ArrayList<Future<?>>();
            for (int t = 0; t < 4; t++) {
                int base = t * 1000;
                done.add(
                        pool.submit(
                                () -> {
                                    for (int r = 0; r < 150; r++) {
                                        // every round takes the fallback lookup, under contention
                                        if (reentrantRound(code, base + r) != (base + r + 6) * 10) {
                                            wrong.incrementAndGet();
                                        }
                                    }
                                }));
            }
            for (var f : done) {
                f.get();
            }
        } finally {
            stop.set(true);
            pool.shutdownNow();
        }
        assertEquals(0, wrong.get(), "a re-entrant call reached the wrong instance");
    }

    // a's host calls b, whose host calls back into a, which answers inner: (inner + 6) * 10
    private static int reentrantRound(NativeCode code, int inner) {
        var aRef = new AtomicReference<Instance>();
        var aDepth = new AtomicInteger();
        var bRef = new AtomicReference<Instance>();
        IntSupplier aHost =
                () -> {
                    if (aDepth.incrementAndGet() > 1) {
                        aDepth.decrementAndGet();
                        return inner;
                    }
                    try {
                        return callHost(bRef.get()) * 10;
                    } finally {
                        aDepth.decrementAndGet();
                    }
                };
        try (var a = buildShared(code, table(), aHost);
                var b = buildShared(code, table(), () -> callHost(aRef.get()) + 6)) {
            aRef.set(a);
            bRef.set(b);
            return callHost(a);
        }
    }

    @Test
    public void aDroppedInstancesFunctionsStayCallableThroughATable() throws Exception {
        // compiled apart, so nothing but the dropped owners keeps the owners' code mapped
        var ownerCode = compile(SHARED_TABLE);
        var table = table();
        try (var caller = buildShared(compile(SHARED_TABLE), table, () -> 2)) {
            for (int round = 0; round < 50; round++) {
                putAndDrop(ownerCode, table, round);
                System.gc();
                // the table keeps the owner, so its code, its function and its import
                assertTrue(JffiSharedCode.isLive(ownerCode), "the owner's code, round " + round);
                assertEquals(round, ci(caller, 0), "its defined function, round " + round);
                assertEquals(round, ci(caller, 1), "its import, round " + round);
            }
        }
    }

    // in its own frame, so nothing but the table holds the instance afterwards
    private static void putAndDrop(NativeCode code, TableInstance table, int id) {
        var owner = buildShared(code, table, () -> id);
        owner.export("put").apply(0);
        owner.export("putImport").apply(1);
    }

    @Test
    public void codeOutlivesTheInstancesThatAreGone() throws Exception {
        var code = compile(ROUNDTRIP);
        var survivor = build(code, 7);
        var gone = new ArrayList<WeakReference<Instance>>();
        for (int i = 0; i < 20; i++) {
            var instance = build(code, i);
            assertEquals(i + 20, sum(instance));
            instance.close();
            gone.add(new WeakReference<>(instance));
        }
        assertTrue(
                collected(() -> gone.stream().allMatch(ref -> ref.get() == null)),
                "the closed instances were never collected");
        assertTrue(JffiSharedCode.isLive(code), "the survivor still holds the code");
        assertEquals(27, sum(survivor));
        survivor.close();
    }

    @Test
    public void mappingIsReleasedWithTheLastInstanceAndMadeAgain() throws Exception {
        var code = compile(ROUNDTRIP);
        long before = JffiSharedCode.mapped();
        // all open while counting, so no collection between builds can drop the mapping
        var instances = new ArrayList<Instance>();
        for (int i = 0; i < 3; i++) {
            instances.add(build(code, i));
        }
        assertEquals(1, JffiSharedCode.mapped() - before);
        long address = JffiSharedCode.mappedAddress(code);
        assertTrue(JffiSharedCode.isMapped(address), "the instances use a mapped region");
        instances.forEach(Instance::close);
        instances.clear();
        assertTrue(
                collected(() -> !JffiSharedCode.isLive(code)),
                "the mapping outlived every instance using it");
        // dropped from the mapped set by the cleanup that unmaps the region and frees the
        // stubs, as it runs: this proves the cleanup ran, not that the unmap succeeded
        assertTrue(
                collected(() -> !JffiSharedCode.isMapped(address)),
                "the region's cleanup never ran");

        try (var again = build(code, 5)) {
            assertEquals(2, JffiSharedCode.mapped() - before, "a new instance maps the code again");
            assertEquals(25, sum(again));
        }
    }

    @Test
    public void codeStaysMappedWhileAnInstanceUsesIt() throws Exception {
        var code = compile(ROUNDTRIP);
        try (var instance = build(code, 3)) {
            assertFalse(
                    collected(() -> !JffiSharedCode.isLive(code), 20),
                    "released under a live instance");
            assertEquals(23, sum(instance));
        }
    }

    // collects until done, or gives up
    private static boolean collected(BooleanSupplier done) throws InterruptedException {
        return collected(done, 500);
    }

    private static boolean collected(BooleanSupplier done, int tries) throws InterruptedException {
        for (int i = 0; i < tries; i++) {
            if (done.getAsBoolean()) {
                return true;
            }
            System.gc();
            Thread.sleep(10);
        }
        return done.getAsBoolean();
    }

    private static long sum(Instance instance) {
        return instance.export("callRetPairSum").apply()[0];
    }

    private static int callHost(Instance instance) {
        return (int) instance.export("callHost").apply()[0];
    }

    private static int ci(Instance instance, int slot) {
        return (int) instance.export("ci").apply(slot)[0];
    }

    private static TableInstance table() {
        return JffiNativeMachineFactory.createImportTable(
                new Table(ValType.FuncRef, new TableLimits(4, 4)), Value.REF_NULL_VALUE);
    }

    // every host function answers with values of its own instance, k
    private static Instance build(NativeCode code, int k) {
        var imports =
                ImportValues.builder()
                        .addFunction(
                                new HostFunction(
                                        "host",
                                        "retF32",
                                        FunctionType.of(List.of(), List.of(ValType.F32)),
                                        (inst, args) -> new long[] {Value.floatToLong(k + 0.5f)}),
                                new HostFunction(
                                        "host",
                                        "retF64",
                                        FunctionType.of(List.of(), List.of(ValType.F64)),
                                        (inst, args) -> new long[] {Value.doubleToLong(k + 0.25d)}),
                                new HostFunction(
                                        "host",
                                        "takeI32",
                                        FunctionType.of(List.of(ValType.I32), List.of(ValType.I32)),
                                        (inst, args) -> new long[] {args[0] == -1L ? k : -k}),
                                new HostFunction(
                                        "host",
                                        "retPair",
                                        FunctionType.of(
                                                List.of(), List.of(ValType.I32, ValType.I32)),
                                        (inst, args) -> new long[] {k, 20}))
                        .build();
        return JffiNativeMachineFactory.builder(ROUNDTRIP)
                .withImportValues(imports)
                .withPrecompiledCode(code)
                .build();
    }

    private static Instance buildShared(NativeCode code, TableInstance table, IntSupplier id) {
        var imports =
                ImportValues.builder()
                        .addFunction(
                                new HostFunction(
                                        "host",
                                        "id",
                                        FunctionType.of(List.of(), List.of(ValType.I32)),
                                        (inst, args) -> new long[] {id.getAsInt()}))
                        .addTable(new ImportTable("env", "t", table))
                        .build();
        return JffiNativeMachineFactory.builder(SHARED_TABLE)
                .withImportValues(imports)
                .withPrecompiledCode(code)
                .build();
    }
}
