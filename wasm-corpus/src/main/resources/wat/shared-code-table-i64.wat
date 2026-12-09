;; shared-code-table.wat with its import returning i64 instead of i32: the same
;; counts, so native code for one passes the other's count checks, but the
;; import has another type.
(module
  (type $r (func (result i64)))
  (import "host" "id" (func $id (result i64)))
  (import "env" "t" (table 4 funcref))
  (func $callHost (export "callHost") (result i64) call $id)
  (func (export "put") (param i32) (table.set (local.get 0) (ref.func $callHost)))
  (func (export "putImport") (param i32) (table.set (local.get 0) (ref.func $id)))
  (func (export "ci") (param i32) (result i64) (call_indirect (type $r) (local.get 0)))
  (elem declare func $callHost $id)
)
