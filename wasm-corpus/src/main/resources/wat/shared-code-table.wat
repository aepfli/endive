;; Instances of one module, sharing a table: each puts its own defined function
;; and its own imported function there, and calls what the others put.
(module
  (type $r (func (result i32)))
  (import "host" "id" (func $id (result i32)))
  (import "env" "t" (table 4 funcref))
  (func $callHost (export "callHost") (result i32) call $id)
  (func (export "put") (param i32) (table.set (local.get 0) (ref.func $callHost)))
  (func (export "putImport") (param i32) (table.set (local.get 0) (ref.func $id)))
  (func (export "ci") (param i32) (result i32) (call_indirect (type $r) (local.get 0)))
  (elem declare func $callHost $id)
)
