using System;

namespace Lokad.SafeTensors;

public sealed class SafeTensorTensor
{
    public SafeTensorTensor(
        string name,
        SafeTensorDtype dtype,
        ReadOnlyMemory<long> shape,
        ReadOnlyMemory<byte> data)
    {
        if (string.IsNullOrWhiteSpace(name))
        {
            throw new ArgumentException("Tensor name must be non-empty.", nameof(name));
        }

        Name = name.Trim();
        Dtype = dtype;
        Shape = shape.ToArray();
        Data = data;

        ValidateShape(Shape);
        var expected = ComputeByteLength(Shape, dtype);
        if ((ulong)Data.Length != expected)
        {
            throw new ArgumentException(
                $"Tensor '{Name}' byte length mismatch: expected {expected} but got {Data.Length}.",
                nameof(data));
        }
    }

    public string Name { get; }

    public SafeTensorDtype Dtype { get; }

    public long[] Shape { get; }

    public ReadOnlyMemory<byte> Data { get; }

    internal static void ValidateShape(ReadOnlySpan<long> shape)
    {
        for (var i = 0; i < shape.Length; i++)
        {
            if (shape[i] < 0)
            {
                throw new ArgumentOutOfRangeException(nameof(shape), "Shape dimensions must be >= 0.");
            }
        }
    }

    internal static ulong ComputeByteLength(ReadOnlySpan<long> shape, SafeTensorDtype dtype)
    {
        ulong elementCount = 1;
        for (var i = 0; i < shape.Length; i++)
        {
            elementCount = checked(elementCount * (ulong)shape[i]);
        }

        return checked(elementCount * (ulong)dtype.SizeInBytes());
    }
}
