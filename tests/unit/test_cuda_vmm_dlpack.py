"""Exercise DLPack capsule ownership without loading the CUDA driver."""
import ctypes
from unittest import TestCase
from unittest.mock import Mock, patch

from tinyllm.kv_cache import cuda_vmm as vmm


class CudaDriverErrorTest(TestCase):
    def test_allocation_failure_has_a_distinct_oom_error(self):
        driver = vmm._CudaDriver.__new__(vmm._CudaDriver)
        driver.lib = object()
        with self.assertRaisesRegex(vmm.CudaVMMOutOfMemory, "cuMemCreate failed"):
            driver._check(vmm._CUDA_ERROR_OUT_OF_MEMORY, "cuMemCreate")


class DLPackCapsuleTest(TestCase):
    def make_capsule(self, name):
        managed = vmm._DLManagedTensor()
        address = ctypes.addressof(managed)
        buffer = Mock()
        vmm._DLPACK_OWNERS[address] = vmm._DLPackOwner(buffer, managed, None, None)
        self.addCleanup(vmm._DLPACK_OWNERS.pop, address, None)
        capsule = vmm._PY_CAPSULE_NEW(
            address, name, ctypes.cast(vmm._CAPSULE_DESTRUCTOR, ctypes.c_void_p),
        )
        return capsule, managed, buffer

    def test_unconsumed_capsule_releases_buffer(self):
        capsule, managed, buffer = self.make_capsule(b"dltensor")
        del capsule
        buffer.close.assert_called_once_with()
        self.assertNotIn(ctypes.addressof(managed), vmm._DLPACK_OWNERS)

    def test_consumed_capsule_leaves_buffer_for_tensor_deleter(self):
        capsule, managed, buffer = self.make_capsule(b"used_dltensor")
        with patch.object(ctypes.pythonapi.PyCapsule_GetName, "argtypes", [ctypes.py_object]):
            del capsule
        buffer.close.assert_not_called()

        vmm._DLPACK_DELETER(ctypes.pointer(managed))
        buffer.close.assert_called_once_with()
        self.assertNotIn(ctypes.addressof(managed), vmm._DLPACK_OWNERS)
