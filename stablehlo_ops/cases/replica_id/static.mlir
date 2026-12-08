module {
  func.func @main() -> tensor<ui32> {
    %id = stablehlo.replica_id : tensor<ui32>
    return %id : tensor<ui32>
  }
}
