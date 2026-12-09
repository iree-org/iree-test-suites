module {
  func.func @main(%real: tensor<4xf32>, %imag: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
    // The interpreter lacks FFT. Compute the four-point DFT with its Fourier matrix.
    %input = stablehlo.complex %real, %imag : tensor<4xcomplex<f32>>
    %fourier = stablehlo.constant dense<[
      [(1.0, 0.0), (1.0, 0.0), (1.0, 0.0), (1.0, 0.0)],
      [(1.0, 0.0), (0.0, -1.0), (-1.0, 0.0), (0.0, 1.0)],
      [(1.0, 0.0), (-1.0, 0.0), (1.0, 0.0), (-1.0, 0.0)],
      [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)]
    ]> : tensor<4x4xcomplex<f32>>
    %spectrum = stablehlo.dot_general %fourier, %input, contracting_dims = [1] x [0] : (tensor<4x4xcomplex<f32>>, tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>>
    %re = stablehlo.real %spectrum : (tensor<4xcomplex<f32>>) -> tensor<4xf32>
    %im = stablehlo.imag %spectrum : (tensor<4xcomplex<f32>>) -> tensor<4xf32>
    return %re, %im : tensor<4xf32>, tensor<4xf32>
  }
}
