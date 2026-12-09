package run.endive.redline.experimental.runner.internal;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.ref.WeakReference;
import java.util.Map;
import java.util.Set;
import java.util.WeakHashMap;
import java.util.concurrent.ConcurrentHashMap;
import run.endive.redline.experimental.api.NativeCode;
import run.endive.redline.experimental.api.internal.NativeFootprint;
import run.endive.wasm.WasmEngineException;
import run.endive.wasm.types.FunctionType;

/**
 * The executable copy of a {@link NativeCode}, shared by every machine linked from it.
 *
 * <p>The only part of the image that depends on an instance is the stub slot of each import
 * trampoline. The stubs written there find their instance through the context pointer
 * compiled code passes them, so one mapping serves every instance. Machines hold this
 * strongly; once none does, the arena unmaps the region and frees the stubs.
 */
final class SharedCode {

    private static final long PAGE_SIZE = 4096;

    // mappings made, for tests to see they are shared
    private static long mapped;

    // addresses of the regions still mapped, for tests to see one released
    private static final Set<Long> MAPPED = ConcurrentHashMap.newKeySet();

    // NativeCode keeps identity equality, so this is keyed by the object
    private static final Map<NativeCode, WeakReference<SharedCode>> CACHE = new WeakHashMap<>();

    private final Arena arena = Arena.ofAuto();
    // a global view: downcalls keep it without keeping the arena
    private final MemorySegment region;

    private SharedCode(NativeCode code, FunctionType[] importTypes) {
        byte[] image = code.image();
        long size = (Math.max(image.length, 1) + PAGE_SIZE - 1) & -PAGE_SIZE;
        try {
            region = PanamaExecutor.mmapReadWrite(size);
            long charged = size + NativeFootprint.MAPPING_COST;
            PanamaExecutor.unmapWith(arena, region, () -> charged);
            NativeFootprint.allocated(charged);
            // dropped by the arena that unmaps the region, so tests can see it go
            long addr = region.address();
            MAPPED.add(addr);
            region.reinterpret(arena, ignored -> MAPPED.remove(addr));
            MemorySegment.copy(MemorySegment.ofArray(image), 0, region, 0, image.length);
            for (int funcId = 0; funcId < importTypes.length; funcId++) {
                var stub = NativeMachine.createImportStub(funcId, importTypes[funcId], arena);
                region.set(
                        ValueLayout.JAVA_LONG_UNALIGNED,
                        code.importStubSlotOffset(funcId),
                        stub.address());
            }
            PanamaExecutor.mprotectExec(region, size);
        } catch (WasmEngineException e) {
            throw e;
        } catch (Throwable e) {
            throw new WasmEngineException("Failed to map native code", e);
        }
    }

    /** How many mappings have been made, shared or not. */
    static synchronized long mapped() {
        return mapped;
    }

    /** The address of the mapping of {@code code}, or 0 when it has none; for tests. */
    static synchronized long mappedAddress(NativeCode code) {
        var ref = CACHE.get(code);
        var shared = ref == null ? null : ref.get();
        return shared == null ? 0L : shared.region.address();
    }

    /** Whether the region at {@code address} is still mapped; for tests. */
    static boolean isMapped(long address) {
        return MAPPED.contains(address);
    }

    /** Whether {@code code} is mapped, for tests to see a mapping is released. */
    static synchronized boolean isLive(NativeCode code) {
        var ref = CACHE.get(code);
        return ref != null && ref.get() != null;
    }

    /** Returns the mapping of {@code code}, making it if no live machine shares one. */
    static synchronized SharedCode of(NativeCode code, FunctionType[] importTypes) {
        var ref = CACHE.get(code);
        var shared = ref == null ? null : ref.get();
        if (shared == null) {
            shared = new SharedCode(code, importTypes);
            CACHE.put(code, new WeakReference<>(shared));
            mapped++;
        }
        return shared;
    }

    /** The start of the executable image. */
    MemorySegment region() {
        return region;
    }
}
