package run.endive.redline.experimental.api.internal;

import java.util.ArrayList;
import java.util.HashMap;
import run.endive.wasm.WasmModule;
import run.endive.wasm.types.ExternalType;
import run.endive.wasm.types.FunctionImport;
import run.endive.wasm.types.FunctionType;

/**
 * Builds canonical type maps for call_indirect type checking.
 * Structurally equal FunctionTypes get the same canonical index.
 */
public final class TypeMapUtils {

    private TypeMapUtils() {}

    public static int[] buildCanonicalTypeMap(WasmModule module) {
        var ts = module.typeSection();
        int count = ts.subTypeCount();
        int[] map = new int[count];
        var seen = new HashMap<FunctionType, Integer>();
        for (int i = 0; i < count; i++) {
            FunctionType ft = ts.getType(i);
            Integer canonical = seen.get(ft);
            if (canonical != null) {
                map[i] = canonical;
            } else {
                seen.put(ft, i);
                map[i] = i;
            }
        }
        return map;
    }

    /**
     * The types {@code module} declares for its function imports, in function id order: what
     * the import trampolines in its native code were compiled for.
     */
    public static FunctionType[] functionImportTypes(WasmModule module) {
        var types = new ArrayList<FunctionType>();
        for (int i = 0; i < module.importSection().importCount(); i++) {
            var imp = module.importSection().getImport(i);
            if (imp.importType() == ExternalType.FUNCTION) {
                types.add(
                        (FunctionType)
                                module.typeSection().getType(((FunctionImport) imp).typeIndex()));
            }
        }
        return types.toArray(new FunctionType[0]);
    }

    /** Whether {@code module} declares exactly {@code types} for its function imports. */
    public static boolean functionImportTypesMatch(WasmModule module, FunctionType[] types) {
        int funcId = 0;
        for (int i = 0; i < module.importSection().importCount(); i++) {
            var imp = module.importSection().getImport(i);
            if (imp.importType() == ExternalType.FUNCTION) {
                var type = module.typeSection().getType(((FunctionImport) imp).typeIndex());
                if (funcId >= types.length || !types[funcId].equals(type)) {
                    return false;
                }
                funcId++;
            }
        }
        return funcId == types.length;
    }
}
