from typing import Dict, Optional, List
class FileInfo:
    def __init__(self, filename: str, purpose: str, file_path: str):
        self.filename = filename
        self.purpose = purpose
        self.file_path = file_path

    def __str__(self) -> str:
        return f"FileInfo(filename={self.filename}, purpose={self.purpose}, file_path={self.file_path})"

    def __repr__(self) -> str:
        return f"FileInfo(filename={self.filename}, purpose={self.purpose}, file_path={self.file_path})"


class FileManager:
    def __init__(self):
        # Mapping from filename to file information
        self._file_map: Dict[str, FileInfo] = {}

    def add_file(self, filename: str, purpose: str, file_path: str) -> None:
        """Add file information to the manager

        Args:
            filename: The name of the file
            purpose: Description of the file's purpose
            file_path: Path to the file
        """
        self._file_map[file_path] = FileInfo(filename, purpose, file_path)

    def remove_file(self, file_path: str) -> bool:
        """Remove file information from the manager

        Args:
            file_path: Path of the file to remove

        Returns:
            bool: Whether the removal was successful
        """
        if file_path in self._file_map:
            del self._file_map[file_path]
            return True
        return False

    def update_file(self, file_path: str, filename: Optional[str] = None, purpose: Optional[str] = None) -> bool:
        """Update file information

        Args:
            filename: Name of the file to update
            purpose: New description of the file's purpose, unchanged if None
            file_path: New path to the file, unchanged if None

        Returns:
            bool: Whether the update was successful
        """
        if file_path not in self._file_map:
            return False

        if purpose is not None:
            self._file_map[file_path].purpose = purpose
        if filename is not None:
            self._file_map[file_path].filename = filename
        return True


    def list_all_files(self) -> List[FileInfo]:
        """Get information for all files

        Returns:
            List[FileInfo]: List of all file information
        """
        return list(self._file_map.values())
