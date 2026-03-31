namespace Lokad.SafeTensors;

public static class SafeTensorSpan
{
    public delegate T ReadOnlyReturns<T>(ReadOnlySpan<byte> span);

    public delegate void ReadOnly(ReadOnlySpan<byte> span);
}
