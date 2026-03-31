using System;
namespace Lokad.SafeTensors;

public sealed class SafeTensorFormatException : Exception
{
    public SafeTensorFormatException(string message)
        : base(message)
    {
    }

    public SafeTensorFormatException(string message, Exception innerException)
        : base(message, innerException)
    {
    }
}
