using System.IO;

namespace Lokad.SafeTensors;

internal interface ISafeTensorStorage : IDisposable
{
    ReadOnlyMemory<byte> GetMemory(long offset, int length);

    T WithSpan<T>(long offset, int length, SafeTensorSpan.ReadOnlyReturns<T> reader);

    void WithSpan(long offset, int length, SafeTensorSpan.ReadOnly reader);

    Stream OpenStream(long offset, long length);
}
