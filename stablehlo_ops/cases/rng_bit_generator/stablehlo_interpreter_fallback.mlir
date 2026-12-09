module {
  func.func @main(%seed: tensor<2xui64>) -> (tensor<2xui64>, tensor<4xui32>) {
    // The pinned StableHLO interpreter cannot evaluate rng_bit_generator.
    // In order to still reuse the stableHLO interpreter mechanism we use for comparing to the reference
    // We just save the expected result in this file (seed leads to deterministic results)
    // and compare this against IREE's output
    %state = stablehlo.constant dense<[1, 4]> : tensor<2xui64>
    %bits = stablehlo.constant dense<[43444564, 2150618427, 3979645651, 3745730563]> : tensor<4xui32>
    return %state, %bits : tensor<2xui64>, tensor<4xui32>
  }
}
