using System.IO;

namespace Lokad.SafeTensors;

internal sealed class SafeTensorInMemoryStorage : ISafeTensorStorage
{
    private readonly byte[] _bytes;

    public SafeTensorInMemoryStorage(byte[] bytes)
    {
        _bytes = bytes ?? throw new ArgumentNullException(nameof(bytes));
    }

    public ReadOnlyMemory<byte> GetMemory(long offset, int length)
    {
        ValidateRange(offset, length);
        return new ReadOnlyMemory<byte>(_bytes, checked((int)offset), length);
    }

    public T WithSpan<T>(long offset, int length, SafeTensorSpan.ReadOnlyReturns<T> reader)
    {
        ArgumentNullException.ThrowIfNull(reader);
        ValidateRange(offset, length);
        return reader(new ReadOnlySpan<byte>(_bytes, checked((int)offset), length));
    }

    public void WithSpan(long offset, int length, SafeTensorSpan.ReadOnly reader)
    {
        ArgumentNullException.ThrowIfNull(reader);
        ValidateRange(offset, length);
        reader(new ReadOnlySpan<byte>(_bytes, checked((int)offset), length));
    }

    public Stream OpenStream(long offset, long length)
    {
        ValidateRange(offset, length);
        return new MemoryStream(_bytes, checked((int)offset), checked((int)length), writable: false, publiclyVisible: true);
    }

    public void Dispose()
    {
    }

    private void ValidateRange(long offset, long length)
    {
        if (offset < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(offset));
        }

        if (length < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(length));
        }

        if (offset > int.MaxValue || length > int.MaxValue || offset + length > _bytes.LongLength)
        {
            throw new ArgumentOutOfRangeException(nameof(length), "Requested range exceeds the in-memory safetensor storage.");
        }
    }
}
