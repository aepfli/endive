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
import run.endive.redline.experimental.api.internal.TypeMapUtils;
import run.endive.wasm.WasmEngineException;
import run.endive.wasm.WasmModule;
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
    // the stubs' types; holds no reference to the NativeCode, so the cache can drop it
    private final FunctionType[] importTypes;

    private SharedCode(NativeCode code, FunctionType[] importTypes) {
        this.importTypes = importTypes;
        byte[] image = code.image();
        long size = (Math.max(image.length, 1) + PAGE_SIZE - 1) & -PAGE_SIZE;
        try {
            region = PanamaExecutor.mmapReadWrite(size);
            long charged = size + NativeFootprint.MAPPING_COST;
            long addr = region.address();
            // One cleanup, so the address leaves the mapped set before the unmap that could
            // let a new mapping reuse it, whatever order the arena runs its cleanups in
            region.reinterpret(
                    arena,
                    r -> {
                        MAPPED.remove(addr);
                        PanamaExecutor.unmapQuietly(r);
                        NativeFootprint.freed(charged);
                    });
            NativeFootprint.allocated(charged);
            MemorySegment.copy(MemorySegment.ofArray(image), 0, region, 0, image.length);
            for (int funcId = 0; funcId < importTypes.length; funcId++) {
                var stub = NativeMachine.createImportStub(funcId, importTypes[funcId], arena);
                region.set(
                        ValueLayout.JAVA_LONG_UNALIGNED,
                        code.importStubSlotOffset(funcId),
                        stub.address());
            }
            PanamaExecutor.mprotectExec(region, size);
            // only a mapping that is ready counts as mapped
            MAPPED.add(addr);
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

    /**
     * Returns the mapping of {@code code} for {@code module}, making it if no live machine
     * shares one. The stubs take the types {@code module} declares for its imports, so a
     * module declaring others cannot share them.
     */
    static synchronized SharedCode of(NativeCode code, WasmModule module) {
        var ref = CACHE.get(code);
        var shared = ref == null ? null : ref.get();
        if (shared == null) {
            shared = new SharedCode(code, TypeMapUtils.functionImportTypes(module));
            CACHE.put(code, new WeakReference<>(shared));
            mapped++;
        } else if (!TypeMapUtils.functionImportTypesMatch(module, shared.importTypes)) {
            throw new WasmEngineException(
                    "Native code is shared with a module whose function imports have other types");
        }
        return shared;
    }

    /** The start of the executable image. */
    MemorySegment region() {
        return region;
    }
}
