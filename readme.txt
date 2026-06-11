Deep scan:

Input:
spatial_stream: Float32 [batch_size, 3, 224, 224] (standard ImageNet normalization)

freq_stream: Float32 [batch_size, 1024] (1D array of 2D FFT with a 64x64 center blindspot)

forensic_stream: Float32 [batch_size, 3, 224, 224] (Error level analysis map, JPEG quality=90, ImageNet normalization)

Output:

prediction_logits: Float32 [batch_size, 2] (Raw logits. requires Softmax and Argmax. class 0 = real, class 1 = fake)

Quick scan:

Input:
images: Float32 [batch_size, 3, 224, 224] (standard ImageNet normalization).

freq_tensors: Float32 [batch_size, 1024] (1D flattened array of a 32x32 centercropped FFT magnitude map, shifted and logged).

metadata_flags: Float32 [batch_size, 2] (Binary floats: [has_exif, has_c2pa]).

Output:

prediction_logits: Float32 [batch_size, 2] (Raw logits Class 0 = Real, Class 1 = Fake).