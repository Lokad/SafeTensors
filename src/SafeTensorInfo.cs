using System;

namespace Lokad.SafeTensors;

public sealed class SafeTensorInfo
{
    public SafeTensorInfo(
        string name,
        SafeTensorDtype dtype,
        ReadOnlyMemory<long> shape,
        long dataOffset,
        long dataLength)
    {
        if (string.IsNullOrWhiteSpace(name))
        {
            throw new ArgumentException("Tensor name must be non-empty.", nameof(name));
        }

        if (dataOffset < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(dataOffset), "Data offset must be >= 0.");
        }

        if (dataLength < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(dataLength), "Data length must be >= 0.");
        }

        Name = name.Trim();
        Dtype = dtype;
        Shape = shape.ToArray();
        DataOffset = dataOffset;
        DataLength = dataLength;
    }

    public string Name { get; }

    public SafeTensorDtype Dtype { get; }

    public long[] Shape { get; }

    public long DataOffset { get; }

    public long DataLength { get; }
}
