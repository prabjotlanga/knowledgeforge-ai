"""Bound multipart uploads before parsing document content."""
import re
import subprocess
import sys
from pathlib import Path

from fastapi import HTTPException
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

MAX_TEXT = 8_000_000
MAX_PAGES = 1500


async def read_upload(request, limit):
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "multipart/form-data":
        raise HTTPException(415, "Expected a multipart document upload.")
    # Allow room for the browser's boundary and part headers, even at the file limit.
    budget = limit + 65536
    length = request.headers.get("content-length")
    if length is not None:
        if not re.fullmatch(r"[0-9]{1,20}", length):
            raise HTTPException(400, "Invalid upload length.")
        if int(length) > budget:
            raise HTTPException(413, "Upload request exceeds the size limit.")

    async def bounded():
        received = 0
        async for part in request.stream():
            received += len(part)
            if received > budget:
                raise HTTPException(413, "Upload request exceeds the size limit.")
            yield part

    try:
        form = await MultiPartParser(request.headers, bounded(), max_files=1, max_fields=0).parse()
    except MultiPartException as exc:
        raise HTTPException(400, "Send exactly one document without extra fields.") from exc
    file = form.get("file")
    if not isinstance(file, UploadFile):
        await form.close()
        raise HTTPException(400, "Missing document.")
    return file


def validate(file):
    name = file.filename or ""
    if (not name.strip() or len(name.encode()) > 255 or name != name.strip()
            or re.search(r"[/\\\x00-\x1f\x7f\u202a-\u202e\u2066-\u2069]", name)):
        raise HTTPException(400, "Use a plain filename without paths or control characters.")
    extension = Path(name).suffix.lower()
    header = file.file.read(5)
    file.file.seek(0)
    if extension not in {".pdf", ".md", ".txt"}:
        raise HTTPException(415, "Use a PDF, Markdown or text file.")
    if (extension == ".pdf") != (header == b"%PDF-"):
        raise HTTPException(400, "PDF signature and filename disagree.")
    return name


def pages(file, name):
    if name.lower().endswith(".pdf"):
        # The worker has no access to the server's environment credentials.
        try:
            result = subprocess.run(
                [sys.executable, "-I", str(Path(__file__).with_name("pdf_worker.py")),
                 str(MAX_PAGES), str(MAX_TEXT)], stdin=file.file, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, timeout=30, env={}, check=False)
        except subprocess.TimeoutExpired as exc:
            raise HTTPException(413, "PDF processing timed out. Split the document.") from exc
        if result.returncode == 2 or result.returncode < 0:
            raise HTTPException(413, "PDF exceeds the page, text or processing limit.")
        if result.returncode:
            raise HTTPException(400, "Use a readable, unencrypted PDF.")
        return result.stdout.decode().split("\0")
    text = file.file.read().decode("utf-8-sig")
    if len(text) > MAX_TEXT:
        raise HTTPException(413, "Document exceeds the extracted text limit.")
    if re.search(r"[\x00-\x08\x0b\x0e-\x1f\x7f]", text):
        raise HTTPException(400, "Binary data is not supported.")
    return [text]
