#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <embree4/rtcore.h>

typedef struct {
    PyObject_HEAD
    RTCDevice device;
    RTCScene scene;
    float *vertices;
    unsigned int *indices;
    size_t vertex_count;
    size_t face_count;
} Embree4SceneObject;

typedef struct {
    struct RTCRayQueryContext context;
    unsigned int ignore_prim_id;
} PyRTXOcclusionContext;

enum { PYRTX_INTERSECT_PACKET_SIZE = 8 };

static void
ignore_origin_face_filter(const struct RTCFilterFunctionNArguments *args)
{
    if (!args || !args->valid || !args->hit || !args->context || args->N != 1) {
        return;
    }
    PyRTXOcclusionContext *ctx = (PyRTXOcclusionContext *)args->context;
    const unsigned int prim_id = ((const unsigned int *)args->hit)[5 * args->N];
    if (prim_id == ctx->ignore_prim_id) {
        args->valid[0] = 0;
    }
}

static void
Embree4Scene_dealloc(Embree4SceneObject *self)
{
    if (self->scene) {
        rtcReleaseScene(self->scene);
        self->scene = NULL;
    }
    if (self->device) {
        rtcReleaseDevice(self->device);
        self->device = NULL;
    }
    free(self->vertices);
    free(self->indices);
    Py_TYPE(self)->tp_free((PyObject *)self);
}

static int
copy_vertices(PyObject *obj, size_t vertex_count, float **out)
{
    Py_buffer view;
    if (PyObject_GetBuffer(obj, &view, PyBUF_CONTIG_RO) < 0) {
        return -1;
    }
    const size_t expected = vertex_count * 3;
    if ((size_t)view.len != expected * sizeof(double)) {
        PyErr_SetString(PyExc_ValueError, "vertices buffer must contain vertex_count * 3 float64 values");
        PyBuffer_Release(&view);
        return -1;
    }
    float *dst = (float *)malloc(expected * sizeof(float));
    if (!dst) {
        PyErr_NoMemory();
        PyBuffer_Release(&view);
        return -1;
    }
    const double *src = (const double *)view.buf;
    for (size_t i = 0; i < expected; ++i) {
        dst[i] = (float)src[i];
    }
    PyBuffer_Release(&view);
    *out = dst;
    return 0;
}

static int
copy_indices(PyObject *obj, size_t face_count, unsigned int **out)
{
    Py_buffer view;
    if (PyObject_GetBuffer(obj, &view, PyBUF_CONTIG_RO) < 0) {
        return -1;
    }
    const size_t expected = face_count * 3;
    if ((size_t)view.len != expected * sizeof(uint32_t)) {
        PyErr_SetString(PyExc_ValueError, "faces buffer must contain face_count * 3 uint32 values");
        PyBuffer_Release(&view);
        return -1;
    }
    unsigned int *dst = (unsigned int *)malloc(expected * sizeof(unsigned int));
    if (!dst) {
        PyErr_NoMemory();
        PyBuffer_Release(&view);
        return -1;
    }
    memcpy(dst, view.buf, expected * sizeof(unsigned int));
    PyBuffer_Release(&view);
    *out = dst;
    return 0;
}

static int
Embree4Scene_init(Embree4SceneObject *self, PyObject *args, PyObject *kwds)
{
    PyObject *vertices_obj = NULL;
    PyObject *indices_obj = NULL;
    Py_ssize_t vertex_count_arg = 0;
    Py_ssize_t face_count_arg = 0;
    static char *kwlist[] = {"vertices", "vertex_count", "faces", "face_count", NULL};

    if (!PyArg_ParseTupleAndKeywords(
            args, kwds, "OnOn", kwlist, &vertices_obj, &vertex_count_arg, &indices_obj, &face_count_arg)) {
        return -1;
    }
    if (vertex_count_arg <= 0 || face_count_arg <= 0) {
        PyErr_SetString(PyExc_ValueError, "vertex_count and face_count must be positive");
        return -1;
    }

    self->vertex_count = (size_t)vertex_count_arg;
    self->face_count = (size_t)face_count_arg;

    if (copy_vertices(vertices_obj, self->vertex_count, &self->vertices) < 0) {
        return -1;
    }
    if (copy_indices(indices_obj, self->face_count, &self->indices) < 0) {
        return -1;
    }

    self->device = rtcNewDevice(NULL);
    if (!self->device) {
        PyErr_SetString(PyExc_RuntimeError, "rtcNewDevice failed");
        return -1;
    }
    self->scene = rtcNewScene(self->device);
    if (!self->scene) {
        PyErr_SetString(PyExc_RuntimeError, "rtcNewScene failed");
        return -1;
    }
    rtcSetSceneFlags(self->scene, RTC_SCENE_FLAG_ROBUST);

    RTCGeometry geom = rtcNewGeometry(self->device, RTC_GEOMETRY_TYPE_TRIANGLE);
    if (!geom) {
        PyErr_SetString(PyExc_RuntimeError, "rtcNewGeometry failed");
        return -1;
    }

    rtcSetSharedGeometryBuffer(
        geom, RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT3, self->vertices, 0, 3 * sizeof(float), self->vertex_count);
    rtcSetSharedGeometryBuffer(
        geom, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT3, self->indices, 0, 3 * sizeof(unsigned int), self->face_count);

    rtcCommitGeometry(geom);
    rtcAttachGeometry(self->scene, geom);
    rtcReleaseGeometry(geom);
    rtcCommitScene(self->scene);

    if (rtcGetDeviceError(self->device) != RTC_ERROR_NONE) {
        PyErr_SetString(PyExc_RuntimeError, "Embree4 scene build failed");
        return -1;
    }
    return 0;
}

static PyObject *
Embree4Scene_intersect_pairs(Embree4SceneObject *self, PyObject *args)
{
    PyObject *origins_obj = NULL;
    PyObject *dirs_obj = NULL;
    double ray_tnear_arg = 1e-3;
    Py_ssize_t origin_count_arg = 0;
    Py_ssize_t dir_count_arg = 0;
    Py_buffer origins_view;
    Py_buffer dirs_view;
    origins_view.buf = NULL;
    dirs_view.buf = NULL;

    if (!PyArg_ParseTuple(args, "OnOnd", &origins_obj, &origin_count_arg, &dirs_obj, &dir_count_arg, &ray_tnear_arg)) {
        return NULL;
    }
    if (origin_count_arg < 0 || dir_count_arg < 0) {
        PyErr_SetString(PyExc_ValueError, "origin_count and dir_count must be non-negative");
        return NULL;
    }
    if (origin_count_arg != dir_count_arg) {
        PyErr_SetString(PyExc_ValueError, "origin_count and dir_count must match for pairwise intersection");
        return NULL;
    }
    if (!(ray_tnear_arg >= 0.0) || !isfinite(ray_tnear_arg)) {
        PyErr_SetString(PyExc_ValueError, "ray_tnear must be finite and nonnegative");
        return NULL;
    }

    const size_t ray_count = (size_t)origin_count_arg;
    if (PyObject_GetBuffer(origins_obj, &origins_view, PyBUF_CONTIG_RO) < 0) {
        return NULL;
    }
    if (PyObject_GetBuffer(dirs_obj, &dirs_view, PyBUF_CONTIG_RO) < 0) {
        PyBuffer_Release(&origins_view);
        return NULL;
    }
    if ((size_t)origins_view.len != ray_count * 3 * sizeof(double) ||
        (size_t)dirs_view.len != ray_count * 3 * sizeof(double)) {
        PyErr_SetString(PyExc_ValueError, "origins and directions must be flattened float64 xyz buffers");
        PyBuffer_Release(&origins_view);
        PyBuffer_Release(&dirs_view);
        return NULL;
    }

    PyObject *hit_bytes = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(ray_count * sizeof(int64_t)));
    PyObject *point_bytes = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(ray_count * 3 * sizeof(double)));
    if (!hit_bytes || !point_bytes) {
        Py_XDECREF(hit_bytes);
        Py_XDECREF(point_bytes);
        PyBuffer_Release(&origins_view);
        PyBuffer_Release(&dirs_view);
        return NULL;
    }

    int64_t *hit_buf = (int64_t *)PyBytes_AS_STRING(hit_bytes);
    double *point_buf = (double *)PyBytes_AS_STRING(point_bytes);
    const double *origins = (const double *)origins_view.buf;
    const double *dirs = (const double *)dirs_view.buf;

    Py_BEGIN_ALLOW_THREADS
    {
        struct RTCIntersectArguments iargs;
        rtcInitIntersectArguments(&iargs);
        iargs.flags = RTC_RAY_QUERY_FLAG_COHERENT;

        for (size_t base = 0; base < ray_count; base += PYRTX_INTERSECT_PACKET_SIZE) {
            struct RTCRayHit8 rayhit8;
            int valid[PYRTX_INTERSECT_PACKET_SIZE];

            for (size_t lane = 0; lane < PYRTX_INTERSECT_PACKET_SIZE; ++lane) {
                const size_t i = base + lane;

                valid[lane] = 0;
                rayhit8.ray.org_x[lane] = 0.0f;
                rayhit8.ray.org_y[lane] = 0.0f;
                rayhit8.ray.org_z[lane] = 0.0f;
                rayhit8.ray.tnear[lane] = (float)ray_tnear_arg;
                rayhit8.ray.dir_x[lane] = 0.0f;
                rayhit8.ray.dir_y[lane] = 0.0f;
                rayhit8.ray.dir_z[lane] = 0.0f;
                rayhit8.ray.time[lane] = 0.0f;
                rayhit8.ray.tfar[lane] = INFINITY;
                rayhit8.ray.mask[lane] = 0xffffffffu;
                rayhit8.ray.id[lane] = 0u;
                rayhit8.ray.flags[lane] = 0u;
                rayhit8.hit.geomID[lane] = RTC_INVALID_GEOMETRY_ID;
                rayhit8.hit.primID[lane] = RTC_INVALID_GEOMETRY_ID;
                rayhit8.hit.instID[0][lane] = RTC_INVALID_GEOMETRY_ID;

                if (i >= ray_count) {
                    continue;
                }

                hit_buf[i] = -1;
                point_buf[3 * i + 0] = NAN;
                point_buf[3 * i + 1] = NAN;
                point_buf[3 * i + 2] = NAN;

                const double *o = origins + 3 * i;
                const double *d = dirs + 3 * i;
                const double norm = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
                if (!(norm > 0.0)) {
                    continue;
                }

                valid[lane] = -1;
                rayhit8.ray.org_x[lane] = (float)o[0];
                rayhit8.ray.org_y[lane] = (float)o[1];
                rayhit8.ray.org_z[lane] = (float)o[2];
                rayhit8.ray.dir_x[lane] = (float)(d[0] / norm);
                rayhit8.ray.dir_y[lane] = (float)(d[1] / norm);
                rayhit8.ray.dir_z[lane] = (float)(d[2] / norm);
            }

            rtcIntersect8(valid, self->scene, &rayhit8, &iargs);

            for (size_t lane = 0; lane < PYRTX_INTERSECT_PACKET_SIZE; ++lane) {
                const size_t i = base + lane;
                if (i >= ray_count || valid[lane] == 0 || rayhit8.hit.geomID[lane] == RTC_INVALID_GEOMETRY_ID) {
                    continue;
                }

                hit_buf[i] = (int64_t)rayhit8.hit.primID[lane];
                point_buf[3 * i + 0] =
                    (double)rayhit8.ray.org_x[lane] + (double)rayhit8.ray.tfar[lane] * (double)rayhit8.ray.dir_x[lane];
                point_buf[3 * i + 1] =
                    (double)rayhit8.ray.org_y[lane] + (double)rayhit8.ray.tfar[lane] * (double)rayhit8.ray.dir_y[lane];
                point_buf[3 * i + 2] =
                    (double)rayhit8.ray.org_z[lane] + (double)rayhit8.ray.tfar[lane] * (double)rayhit8.ray.dir_z[lane];
            }
        }
    }
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&origins_view);
    PyBuffer_Release(&dirs_view);

    PyObject *result = PyTuple_Pack(2, hit_bytes, point_bytes);
    Py_DECREF(hit_bytes);
    Py_DECREF(point_bytes);
    return result;
}

static PyObject *
Embree4Scene_occluded_directional(Embree4SceneObject *self, PyObject *args)
{
    PyObject *origins_obj = NULL;
    PyObject *dirs_obj = NULL;
    PyObject *ignore_faces_obj = Py_None;
    double ray_tnear_arg = 0.0;
    Py_ssize_t origin_count_arg = 0;
    Py_ssize_t dir_count_arg = 0;
    Py_buffer origins_view;
    Py_buffer dirs_view;
    Py_buffer ignore_faces_view;
    origins_view.buf = NULL;
    dirs_view.buf = NULL;
    ignore_faces_view.buf = NULL;

    if (!PyArg_ParseTuple(
            args, "OnOn|Od", &origins_obj, &origin_count_arg, &dirs_obj, &dir_count_arg, &ignore_faces_obj, &ray_tnear_arg)) {
        return NULL;
    }
    if (origin_count_arg < 0 || dir_count_arg < 0) {
        PyErr_SetString(PyExc_ValueError, "origin_count and dir_count must be non-negative");
        return NULL;
    }
    if (!(ray_tnear_arg >= 0.0) || !isfinite(ray_tnear_arg)) {
        PyErr_SetString(PyExc_ValueError, "ray_tnear must be finite and nonnegative");
        return NULL;
    }

    const size_t origin_count = (size_t)origin_count_arg;
    const size_t dir_count = (size_t)dir_count_arg;
    if (PyObject_GetBuffer(origins_obj, &origins_view, PyBUF_CONTIG_RO) < 0) {
        return NULL;
    }
    if (PyObject_GetBuffer(dirs_obj, &dirs_view, PyBUF_CONTIG_RO) < 0) {
        PyBuffer_Release(&origins_view);
        return NULL;
    }
    if ((size_t)origins_view.len != origin_count * 3 * sizeof(double) ||
        (size_t)dirs_view.len != dir_count * 3 * sizeof(double)) {
        PyErr_SetString(PyExc_ValueError, "origins and directions must be flattened float64 xyz buffers");
        PyBuffer_Release(&origins_view);
        PyBuffer_Release(&dirs_view);
        return NULL;
    }
    if (ignore_faces_obj != Py_None) {
        if (PyObject_GetBuffer(ignore_faces_obj, &ignore_faces_view, PyBUF_CONTIG_RO) < 0) {
            PyBuffer_Release(&origins_view);
            PyBuffer_Release(&dirs_view);
            return NULL;
        }
        if ((size_t)ignore_faces_view.len != origin_count * sizeof(int64_t)) {
            PyErr_SetString(PyExc_ValueError, "ignore_faces must contain origin_count int64 values");
            PyBuffer_Release(&origins_view);
            PyBuffer_Release(&dirs_view);
            PyBuffer_Release(&ignore_faces_view);
            return NULL;
        }
    }

    PyObject *out = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)(origin_count * dir_count));
    if (!out) {
        PyBuffer_Release(&origins_view);
        PyBuffer_Release(&dirs_view);
        if (ignore_faces_view.buf) {
            PyBuffer_Release(&ignore_faces_view);
        }
        return NULL;
    }
    char *out_buf = PyBytes_AS_STRING(out);
    const double *origins = (const double *)origins_view.buf;
    const double *dirs = (const double *)dirs_view.buf;
    const int64_t *ignore_faces = (const int64_t *)ignore_faces_view.buf;

    Py_BEGIN_ALLOW_THREADS
    for (size_t i = 0; i < origin_count; ++i) {
        const double *o = origins + 3 * i;
        const int use_ignore_face =
            ignore_faces && ignore_faces[i] >= 0 && (uint64_t)ignore_faces[i] < (uint64_t)self->face_count;
        for (size_t k = 0; k < dir_count; ++k) {
            const double *d = dirs + 3 * k;
            const double norm = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
            if (!(norm > 0.0)) {
                out_buf[i * dir_count + k] = 0;
                continue;
            }

            struct RTCRay ray;
            ray.org_x = (float)o[0];
            ray.org_y = (float)o[1];
            ray.org_z = (float)o[2];
            ray.dir_x = (float)(d[0] / norm);
            ray.dir_y = (float)(d[1] / norm);
            ray.dir_z = (float)(d[2] / norm);
            ray.tnear = (float)ray_tnear_arg;
            ray.tfar = INFINITY;
            ray.time = 0.0f;
            ray.mask = 0xffffffffu;
            ray.id = 0u;
            ray.flags = 0u;

            struct RTCOccludedArguments oargs;
            rtcInitOccludedArguments(&oargs);
            oargs.flags = RTC_RAY_QUERY_FLAG_COHERENT;
            PyRTXOcclusionContext context;
            if (use_ignore_face) {
                rtcInitRayQueryContext(&context.context);
                context.ignore_prim_id = (unsigned int)ignore_faces[i];
                oargs.context = &context.context;
                oargs.filter = ignore_origin_face_filter;
                oargs.flags |= RTC_RAY_QUERY_FLAG_INVOKE_ARGUMENT_FILTER;
            }
            rtcOccluded1(self->scene, &ray, &oargs);
            out_buf[i * dir_count + k] = (ray.tfar < 0.0f) ? 1 : 0;
        }
    }
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&origins_view);
    PyBuffer_Release(&dirs_view);
    if (ignore_faces_view.buf) {
        PyBuffer_Release(&ignore_faces_view);
    }
    return out;
}

static PyMethodDef Embree4Scene_methods[] = {
    {"intersect_pairs", (PyCFunction)Embree4Scene_intersect_pairs, METH_VARARGS,
     "Return primitive ids and hit points for pairwise rays."},
    {"occluded_directional", (PyCFunction)Embree4Scene_occluded_directional, METH_VARARGS,
     "Return flattened uint8 occlusion mask for origins x directions."},
    {NULL, NULL, 0, NULL}
};

static PyTypeObject Embree4SceneType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "pyRTX._embree4_backend.Scene",
    .tp_basicsize = sizeof(Embree4SceneObject),
    .tp_itemsize = 0,
    .tp_dealloc = (destructor)Embree4Scene_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "Owned Embree4 triangle scene.",
    .tp_methods = Embree4Scene_methods,
    .tp_init = (initproc)Embree4Scene_init,
    .tp_new = PyType_GenericNew,
};

static PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    .m_name = "_embree4_backend",
    .m_doc = "Optional pyRTX Embree4 backend.",
    .m_size = -1,
};

PyMODINIT_FUNC
PyInit__embree4_backend(void)
{
    PyObject *m;
    if (PyType_Ready(&Embree4SceneType) < 0) {
        return NULL;
    }
    m = PyModule_Create(&moduledef);
    if (!m) {
        return NULL;
    }
    Py_INCREF(&Embree4SceneType);
    if (PyModule_AddObject(m, "Scene", (PyObject *)&Embree4SceneType) < 0) {
        Py_DECREF(&Embree4SceneType);
        Py_DECREF(m);
        return NULL;
    }
    return m;
}
