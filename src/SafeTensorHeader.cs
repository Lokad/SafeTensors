using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;

namespace Lokad.SafeTensors;

public sealed class SafeTensorHeader
{
    private readonly IReadOnlyList<SafeTensorInfo> _tensors;
    private readonly IReadOnlyDictionary<string, SafeTensorInfo> _tensorByName;
    private readonly IReadOnlyDictionary<string, string> _metadata;

    internal SafeTensorHeader(
        long fileLength,
        long headerLength,
        long dataSectionStart,
        IReadOnlyList<SafeTensorInfo> tensors,
        IReadOnlyDictionary<string, string> metadata)
    {
        if (fileLength < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(fileLength), "File length must be >= 0.");
        }

        if (headerLength < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(headerLength), "Header length must be >= 0.");
        }

        if (dataSectionStart < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(dataSectionStart), "Data section start must be >= 0.");
        }

        if (dataSectionStart > fileLength)
        {
            throw new ArgumentOutOfRangeException(nameof(dataSectionStart), "Data section start must be <= file length.");
        }

        FileLength = fileLength;
        HeaderLength = headerLength;
        DataSectionStart = dataSectionStart;
        _tensors = tensors ?? throw new ArgumentNullException(nameof(tensors));
        _metadata = metadata ?? throw new ArgumentNullException(nameof(metadata));

        var byName = new Dictionary<string, SafeTensorInfo>(StringComparer.Ordinal);
        for (var i = 0; i < tensors.Count; i++)
        {
            byName.Add(tensors[i].Name, tensors[i]);
        }

        _tensorByName = new ReadOnlyDictionary<string, SafeTensorInfo>(byName);
    }

    public long FileLength { get; }

    public long HeaderLength { get; }

    public long DataSectionStart { get; }

    public IReadOnlyDictionary<string, string> Metadata => _metadata;

    public IReadOnlyList<SafeTensorInfo> Tensors => _tensors;

    public bool Contains(string tensorName)
    {
        return _tensorByName.ContainsKey(tensorName);
    }

    public SafeTensorInfo GetInfo(string tensorName)
    {
        if (!_tensorByName.TryGetValue(tensorName, out var info))
        {
            throw new KeyNotFoundException($"Tensor '{tensorName}' was not found.");
        }

        return info;
    }
}
