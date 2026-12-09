package run.endive.redline.experimental.runner.jffi.internal;

import com.kenai.jffi.Closure;
import com.kenai.jffi.MemoryIO;
import com.kenai.jffi.PageManager;
import java.lang.ref.WeakReference;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Map;
import java.util.Set;
import java.util.WeakHashMap;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicBoolean;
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
 * strongly; once none does, the cleaner unmaps the region and frees the stubs.
 */
final class JffiSharedCode {

    private static final MemoryIO MEM = MemoryIO.getInstance();
    private static final PageManager PM = PageManager.getInstance();

    // mappings made, for tests to see they are shared
    private static long mapped;

    // addresses of the regions still mapped, for tests to see one released
    private static final Set<Long> MAPPED = ConcurrentHashMap.newKeySet();

    // NativeCode keeps identity equality, so this is keyed by the object
    private static final Map<NativeCode, WeakReference<JffiSharedCode>> CACHE = new WeakHashMap<>();

    private final long addr;
    // the stubs' types; holds no reference to the NativeCode, so the cache can drop it
    private final FunctionType[] importTypes;

    private JffiSharedCode(long addr, FunctionType[] importTypes) {
        this.addr = addr;
        this.importTypes = importTypes;
    }

    /** How many mappings have been made, shared or not. */
    static synchronized long mapped() {
        return mapped;
    }

    /** The address of the mapping of {@code code}, or 0 when it has none; for tests. */
    static synchronized long mappedAddress(NativeCode code) {
        var ref = CACHE.get(code);
        var shared = ref == null ? null : ref.get();
        return shared == null ? 0L : shared.addr;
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
    static synchronized JffiSharedCode of(NativeCode code, WasmModule module) {
        var ref = CACHE.get(code);
        var shared = ref == null ? null : ref.get();
        if (shared == null) {
            shared = map(code, TypeMapUtils.functionImportTypes(module));
            CACHE.put(code, new WeakReference<>(shared));
            mapped++;
        } else if (!TypeMapUtils.functionImportTypesMatch(module, shared.importTypes)) {
            throw new WasmEngineException(
                    "Native code is shared with a module whose function imports have other types");
        }
        return shared;
    }

    private static JffiSharedCode map(NativeCode code, FunctionType[] importTypes) {
        byte[] image = code.image();
        int osPageSize = (int) PM.pageSize();
        int osPages = (Math.max(image.length, 1) + osPageSize - 1) / osPageSize;
        long addr = PM.allocatePages(osPages, PageManager.PROT_READ | PageManager.PROT_WRITE);
        if (addr == 0 || addr == -1) {
            throw new WasmEngineException("Failed to allocate executable code pages");
        }
        var stubs = new Closure.Handle[importTypes.length];
        long charged = (long) osPages * osPageSize + NativeFootprint.MAPPING_COST;
        // frees must not reference the shared code, or it would never become unreachable
        // runs at most once, even if registering it with the cleaner fails partway
        var freed = new AtomicBoolean();
        Runnable free =
                () -> {
                    if (!freed.compareAndSet(false, true)) {
                        return;
                    }
                    MAPPED.remove(addr);
                    PM.freePages(addr, osPages);
                    // a disposed slot is reused by other code, so it goes with the region
                    for (var stub : stubs) {
                        if (stub != null) {
                            stub.dispose();
                        }
                    }
                };
        try {
            MEM.putByteArray(addr, image, 0, image.length);
            for (int funcId = 0; funcId < importTypes.length; funcId++) {
                stubs[funcId] = JffiNativeMachine.createImportStub(funcId, importTypes[funcId]);
                // the slot may be unaligned
                byte[] stubAddress =
                        ByteBuffer.allocate(8)
                                .order(ByteOrder.nativeOrder())
                                .putLong(stubs[funcId].getAddress())
                                .array();
                MEM.putByteArray(addr + code.importStubSlotOffset(funcId), stubAddress, 0, 8);
            }
            if (!JffiNativeMemory.protect(
                    addr, osPages, PageManager.PROT_READ | PageManager.PROT_EXEC)) {
                throw new WasmEngineException("Failed to make native code executable");
            }
        } catch (RuntimeException | Error e) {
            free.run();
            throw e;
        }
        JffiSharedCode shared;
        try {
            shared = new JffiSharedCode(addr, importTypes);
            // registered before it is charged, so nothing can leave the region unfreed
            JffiCleaner.register(shared, free, () -> NativeFootprint.freed(charged));
        } catch (RuntimeException | Error e) {
            free.run();
            throw e;
        }
        NativeFootprint.allocated(charged);
        MAPPED.add(addr);
        return shared;
    }

    /** The address of the start of the executable image. */
    long address() {
        return addr;
    }
}
