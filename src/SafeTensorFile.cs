using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.IO;

namespace Lokad.SafeTensors;

public sealed class SafeTensorFile : IDisposable
{
    private readonly ISafeTensorStorage _storage;
    private readonly long _dataSectionStart;
    private readonly IReadOnlyList<SafeTensorInfo> _tensors;
    private readonly IReadOnlyDictionary<string, SafeTensorInfo> _tensorByName;
    private readonly IReadOnlyDictionary<string, string> _metadata;
    private bool _disposed;

    internal SafeTensorFile(
        ISafeTensorStorage storage,
        long dataSectionStart,
        IReadOnlyList<SafeTensorInfo> tensors,
        IReadOnlyDictionary<string, string> metadata)
    {
        _storage = storage ?? throw new ArgumentNullException(nameof(storage));
        _dataSectionStart = dataSectionStart;
        _tensors = tensors ?? throw new ArgumentNullException(nameof(tensors));
        _metadata = metadata ?? throw new ArgumentNullException(nameof(metadata));

        var byName = new Dictionary<string, SafeTensorInfo>(StringComparer.Ordinal);
        for (var i = 0; i < tensors.Count; i++)
        {
            byName.Add(tensors[i].Name, tensors[i]);
        }

        _tensorByName = new ReadOnlyDictionary<string, SafeTensorInfo>(byName);
    }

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

    public ReadOnlyMemory<byte> GetTensorData(string tensorName)
    {
        var info = GetInfo(tensorName);
        if (info.DataLength > int.MaxValue)
        {
            throw new InvalidOperationException(
                $"Tensor '{tensorName}' is {info.DataLength} bytes, which exceeds the maximum size of ReadOnlyMemory<byte>. Use OpenTensorStream instead.");
        }

        return SliceData(info);
    }

    public bool TryGetTensorData(string tensorName, out ReadOnlyMemory<byte> data)
    {
        if (_tensorByName.TryGetValue(tensorName, out var info))
        {
            if (info.DataLength > int.MaxValue)
            {
                data = default;
                return false;
            }

            data = SliceData(info);
            return true;
        }

        data = default;
        return false;
    }

    public T WithTensorSpan<T>(string tensorName, SafeTensorSpan.ReadOnlyReturns<T> reader)
    {
        ArgumentNullException.ThrowIfNull(reader);
        var info = GetInfo(tensorName);
        if (info.DataLength > int.MaxValue)
        {
            throw new InvalidOperationException(
                $"Tensor '{tensorName}' is {info.DataLength} bytes, which exceeds the maximum size of ReadOnlySpan<byte>. Use OpenTensorStream instead.");
        }

        return _storage.WithSpan(
            offset: checked(_dataSectionStart + info.DataOffset),
            length: checked((int)info.DataLength),
            reader);
    }

    public void WithTensorSpan(string tensorName, SafeTensorSpan.ReadOnly reader)
    {
        ArgumentNullException.ThrowIfNull(reader);
        var info = GetInfo(tensorName);
        if (info.DataLength > int.MaxValue)
        {
            throw new InvalidOperationException(
                $"Tensor '{tensorName}' is {info.DataLength} bytes, which exceeds the maximum size of ReadOnlySpan<byte>. Use OpenTensorStream instead.");
        }

        _storage.WithSpan(
            offset: checked(_dataSectionStart + info.DataOffset),
            length: checked((int)info.DataLength),
            reader);
    }

    public Stream OpenTensorStream(string tensorName)
    {
        var info = GetInfo(tensorName);
        return _storage.OpenStream(
            offset: checked(_dataSectionStart + info.DataOffset),
            length: info.DataLength);
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _storage.Dispose();
        _disposed = true;
    }

    private ReadOnlyMemory<byte> SliceData(SafeTensorInfo info)
    {
        var start = checked(_dataSectionStart + info.DataOffset);
        var length = checked((int)info.DataLength);
        return _storage.GetMemory(start, length);
    }
}
