using System.Buffers;
using System.IO;
using System.IO.MemoryMappedFiles;

namespace Lokad.SafeTensors;

internal sealed unsafe class SafeTensorMemoryMappedStorage : ISafeTensorStorage
{
    private readonly MemoryMappedFile _mappedFile;
    private readonly MemoryMappedViewAccessor _viewAccessor;
    private byte* _pointer;
    private bool _disposed;

    public SafeTensorMemoryMappedStorage(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);

        var fullPath = Path.GetFullPath(path);
        var info = new FileInfo(fullPath);
        if (!info.Exists)
        {
            throw new FileNotFoundException($"SafeTensor file '{fullPath}' does not exist.", fullPath);
        }

        Length = info.Length;
        _mappedFile = MemoryMappedFile.CreateFromFile(fullPath, FileMode.Open, mapName: null, capacity: 0, MemoryMappedFileAccess.Read);
        _viewAccessor = _mappedFile.CreateViewAccessor(0, Length, MemoryMappedFileAccess.Read);
        _viewAccessor.SafeMemoryMappedViewHandle.AcquirePointer(ref _pointer);
    }

    public long Length { get; }

    public ReadOnlyMemory<byte> GetMemory(long offset, int length)
    {
        ThrowIfDisposed();
        ValidateRange(offset, length);
        return new MappedMemory(_pointer, offset, length).Memory;
    }

    public T WithSpan<T>(long offset, int length, SafeTensorSpan.ReadOnlyReturns<T> reader)
    {
        ArgumentNullException.ThrowIfNull(reader);
        ThrowIfDisposed();
        ValidateRange(offset, length);
        return reader(CreateSpan(offset, length));
    }

    public void WithSpan(long offset, int length, SafeTensorSpan.ReadOnly reader)
    {
        ArgumentNullException.ThrowIfNull(reader);
        ThrowIfDisposed();
        ValidateRange(offset, length);
        reader(CreateSpan(offset, length));
    }

    public Stream OpenStream(long offset, long length)
    {
        ThrowIfDisposed();
        ValidateRange(offset, length);
        return _mappedFile.CreateViewStream(offset, length, MemoryMappedFileAccess.Read);
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        if (_pointer is not null)
        {
            _viewAccessor.SafeMemoryMappedViewHandle.ReleasePointer();
            _pointer = null;
        }

        _viewAccessor.Dispose();
        _mappedFile.Dispose();
        _disposed = true;
        GC.SuppressFinalize(this);
    }

    ~SafeTensorMemoryMappedStorage()
    {
        Dispose();
    }

    private ReadOnlySpan<byte> CreateSpan(long offset, int length)
    {
        return new ReadOnlySpan<byte>(_pointer + checked((nint)offset), length);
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

        if (offset > Length || length > Length - offset)
        {
            throw new ArgumentOutOfRangeException(nameof(length), "Requested range exceeds the mapped safetensor file.");
        }
    }

    private void ThrowIfDisposed()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
    }

    private sealed unsafe class MappedMemory : MemoryManager<byte>
    {
        private readonly byte* _pointer;
        private readonly long _offset;
        private readonly int _length;

        public MappedMemory(byte* pointer, long offset, int length)
        {
            _pointer = pointer;
            _offset = offset;
            _length = length;
        }

        public override Span<byte> GetSpan()
        {
            return new Span<byte>(_pointer + checked((nint)_offset), _length);
        }

        public override MemoryHandle Pin(int elementIndex = 0)
        {
            return new MemoryHandle(_pointer + checked((nint)_offset) + elementIndex);
        }

        public override void Unpin()
        {
        }

        protected override void Dispose(bool disposing)
        {
        }
    }
}
