"""Extract bounded PDF text in a disposable process. Never import the app."""
import sys

from pypdf import PdfReader


def main(max_pages, max_chars):
    if sys.platform == "linux":
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (1024**3, 1024**3))
    try:
        reader = PdfReader(sys.stdin.buffer)
        if reader.is_encrypted:
            return 1
        if len(reader.pages) > max_pages:
            return 2
        for i, page in enumerate(reader.pages):
            text = (page.extract_text() or "").replace("\0", " ")
            max_chars -= len(text)
            if max_chars < 0:
                return 2
            if i:
                sys.stdout.buffer.write(b"\0")
            sys.stdout.buffer.write(text.encode("utf-8"))
    except MemoryError:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]), int(sys.argv[2])))
