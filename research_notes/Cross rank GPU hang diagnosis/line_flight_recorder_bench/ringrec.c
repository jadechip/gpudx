#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <time.h>
#define RING 4096
#define MASK (RING-1)
typedef struct { uintptr_t code; int64_t a; int64_t b; uint64_t ts; } rec_t;
static _Thread_local rec_t ring[RING];
static _Thread_local uint64_t idx = 0;
static _Thread_local uint64_t hash = 1469598103934665603ULL;
static inline uint64_t now(void){ return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }
static PyObject* line_cb(PyObject* self, PyObject* const* args, Py_ssize_t n){
    rec_t* r = &ring[idx++ & MASK];
    r->code = (uintptr_t)args[0];
    r->a = PyLong_AsLongLong(args[1]);
    r->ts = now();
    Py_RETURN_NONE;
}
static PyObject* line_nots_cb(PyObject* self, PyObject* const* args, Py_ssize_t n){
    rec_t* r = &ring[idx++ & MASK];
    r->code = (uintptr_t)args[0];
    r->a = PyLong_AsLongLong(args[1]);
    Py_RETURN_NONE;
}
static PyObject* branch_cb(PyObject* self, PyObject* const* args, Py_ssize_t n){
    rec_t* r = &ring[idx++ & MASK];
    r->code = (uintptr_t)args[0];
    r->a = PyLong_AsLongLong(args[1]);
    r->b = PyLong_AsLongLong(args[2]);
    r->ts = now();
    Py_RETURN_NONE;
}
static PyObject* branch_hash_cb(PyObject* self, PyObject* const* args, Py_ssize_t n){
    /* FNV-1a style rolling hash of (code ptr, src, dst) -- no ring */
    uint64_t h = hash;
    h ^= (uintptr_t)args[0]; h *= 1099511628211ULL;
    h ^= (uint64_t)PyLong_AsLongLong(args[1]); h *= 1099511628211ULL;
    h ^= (uint64_t)PyLong_AsLongLong(args[2]); h *= 1099511628211ULL;
    hash = h;
    Py_RETURN_NONE;
}
static PyObject* get_idx(PyObject* self, PyObject* noargs){ return PyLong_FromUnsignedLongLong(idx); }
static PyObject* get_hash(PyObject* self, PyObject* noargs){ return PyLong_FromUnsignedLongLong(hash); }
static PyMethodDef M[] = {
  {"line", (PyCFunction)(void(*)(void))line_cb, METH_FASTCALL, ""},
  {"line_nots", (PyCFunction)(void(*)(void))line_nots_cb, METH_FASTCALL, ""},
  {"branch", (PyCFunction)(void(*)(void))branch_cb, METH_FASTCALL, ""},
  {"branch_hash", (PyCFunction)(void(*)(void))branch_hash_cb, METH_FASTCALL, ""},
  {"idx", get_idx, METH_NOARGS, ""},
  {"hash", get_hash, METH_NOARGS, ""},
  {NULL,NULL,0,NULL}};
static struct PyModuleDef D = {PyModuleDef_HEAD_INIT, "ringrec", NULL, -1, M};
PyMODINIT_FUNC PyInit_ringrec(void){ return PyModule_Create(&D); }
