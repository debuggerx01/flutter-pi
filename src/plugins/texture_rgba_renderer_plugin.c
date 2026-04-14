#include "texture_rgba_renderer_plugin.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#include <pthread.h>

#include <GLES2/gl2.h>
#include <GLES2/gl2ext.h>

#include "flutter-pi.h"
#include "platformchannel.h"
#include "pluginregistry.h"

#ifndef GL_RGBA8_OES
    #define GL_RGBA8_OES 0x8058
#endif

#ifndef GL_LUMINANCE
    #define GL_LUMINANCE 0x1909
#endif

#ifndef GL_LUMINANCE_ALPHA
    #define GL_LUMINANCE_ALPHA 0x190A
#endif

static FlutterEngine global_engine = NULL;
static FlutterEngineProcTable *g_procs = NULL;

static const char *yuv_vertex_shader_src =
    "attribute vec4 a_position;\n"
    "attribute vec2 a_texCoord;\n"
    "varying vec2 v_texCoord;\n"
    "void main() {\n"
    "    gl_Position = a_position;\n"
    "    v_texCoord = a_texCoord;\n"
    "}\n";

static const char *yuv_fragment_shader_src =
    "precision mediump float;\n"
    "varying vec2 v_texCoord;\n"
    "uniform sampler2D y_tex;\n"
    "uniform sampler2D uv_tex;\n"
    "void main() {\n"
    "    float y = texture2D(y_tex, v_texCoord).r;\n"
    "    float u = texture2D(uv_tex, v_texCoord).r - 0.5;\n"
    "    float v = texture2D(uv_tex, v_texCoord).a - 0.5;\n"
    "    gl_FragColor = vec4(\n"
    "        y + 1.402 * v,\n"
    "        y - 0.344136 * u - 0.714136 * v,\n"
    "        y + 1.772 * u,\n"
    "        1.0);\n"
    "}\n";

static GLuint yuv_program = 0;
static GLint yuv_attr_position = -1;
static GLint yuv_attr_texcoord = -1;
static GLint yuv_uniform_y_tex = -1;
static GLint yuv_uniform_uv_tex = -1;

static GLuint compile_shader(GLenum type, const char *source) {
    GLuint shader = glCreateShader(type);
    glShaderSource(shader, 1, &source, NULL);
    glCompileShader(shader);
    GLint compiled = 0;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &compiled);
    if (!compiled) {
        GLint len = 0;
        glGetShaderiv(shader, GL_INFO_LOG_LENGTH, &len);
        if (len > 0) {
            char *log = (char *) malloc(len);
            glGetShaderInfoLog(shader, len, NULL, log);
            fprintf(stderr, "[texture_rgba_renderer] shader compile error: %s\n", log);
            free(log);
        }
        glDeleteShader(shader);
        return 0;
    }
    return shader;
}

static bool ensure_yuv_program(void) {
    if (yuv_program != 0)
        return true;

    GLuint vs = compile_shader(GL_VERTEX_SHADER, yuv_vertex_shader_src);
    if (vs == 0) return false;

    GLuint fs = compile_shader(GL_FRAGMENT_SHADER, yuv_fragment_shader_src);
    if (fs == 0) {
        glDeleteShader(vs);
        return false;
    }

    GLuint prog = glCreateProgram();
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    glLinkProgram(prog);

    GLint linked = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &linked);
    if (!linked) {
        GLint len = 0;
        glGetProgramiv(prog, GL_INFO_LOG_LENGTH, &len);
        if (len > 0) {
            char *log = (char *) malloc(len);
            glGetProgramInfoLog(prog, len, NULL, log);
            fprintf(stderr, "[texture_rgba_renderer] program link error: %s\n", log);
            free(log);
        }
        glDeleteProgram(prog);
        glDeleteShader(vs);
        glDeleteShader(fs);
        return false;
    }

    glDeleteShader(vs);
    glDeleteShader(fs);

    yuv_program = prog;
    yuv_attr_position = glGetAttribLocation(prog, "a_position");
    yuv_attr_texcoord = glGetAttribLocation(prog, "a_texCoord");
    yuv_uniform_y_tex = glGetUniformLocation(prog, "y_tex");
    yuv_uniform_uv_tex = glGetUniformLocation(prog, "uv_tex");
    return true;
}

struct std_value_hack {
    int type;
    union {
        bool bool_value;
        int32_t int32_value;
        int64_t int64_value;
        double float64_value;
        char *string_value;
        struct {
            const uint8_t *data;
            size_t size;
        } array_data;
    };
};
#define AS_HACK(v) ((struct std_value_hack *) (v))

typedef struct texture_data {
    int64_t key;
    int width;
    int height;
    uint8_t *buffer;
    size_t buffer_size;
    bool is_dirty;

    GLuint y_texture_id;
    GLuint uv_texture_id;
    GLuint fbo;
    GLuint rgb_texture_id;
    bool allocated;
    int allocated_width;
    int allocated_height;

    struct texture_data *next;
} texture_data_t;

static texture_data_t *textures_head = NULL;
static pthread_mutex_t texture_mutex = PTHREAD_MUTEX_INITIALIZER;

#define MAX_ABANDONED_TEXTURES 64
static GLuint abandoned_texture_ids[MAX_ABANDONED_TEXTURES];
static int abandoned_texture_count = 0;

#define MAX_ABANDONED_FBOS 16
static GLuint abandoned_fbo_ids[MAX_ABANDONED_FBOS];
static int abandoned_fbo_count = 0;

static texture_data_t *find_texture(const int64_t key) {
    texture_data_t *curr = textures_head;
    while (curr != NULL) {
        if (curr->key == key)
            return curr;
        curr = curr->next;
    }
    return NULL;
}

static int64_t create_texture(const int64_t key) {
    pthread_mutex_lock(&texture_mutex);
    if (find_texture(key) == NULL) {
        texture_data_t *tex = calloc(1, sizeof(texture_data_t));
        tex->key = key;
        tex->next = textures_head;
        textures_head = tex;
    }
    pthread_mutex_unlock(&texture_mutex);
    return key;
}

static bool close_texture(const int64_t key) {
    pthread_mutex_lock(&texture_mutex);
    texture_data_t **curr = &textures_head;
    while (*curr != NULL) {
        if ((*curr)->key == key) {
            texture_data_t *to_delete = *curr;
            *curr = to_delete->next;

            if (to_delete->y_texture_id != 0) {
                if (abandoned_texture_count < MAX_ABANDONED_TEXTURES) {
                    abandoned_texture_ids[abandoned_texture_count++] = to_delete->y_texture_id;
                }
            }
            if (to_delete->uv_texture_id != 0) {
                if (abandoned_texture_count < MAX_ABANDONED_TEXTURES) {
                    abandoned_texture_ids[abandoned_texture_count++] = to_delete->uv_texture_id;
                }
            }
            if (to_delete->rgb_texture_id != 0) {
                if (abandoned_texture_count < MAX_ABANDONED_TEXTURES) {
                    abandoned_texture_ids[abandoned_texture_count++] = to_delete->rgb_texture_id;
                }
            }
            if (to_delete->fbo != 0) {
                if (abandoned_fbo_count < MAX_ABANDONED_FBOS) {
                    abandoned_fbo_ids[abandoned_fbo_count++] = to_delete->fbo;
                }
            }

            if (to_delete->buffer != NULL) {
                free(to_delete->buffer);
            }
            free(to_delete);
            pthread_mutex_unlock(&texture_mutex);
            return true;
        }
        curr = &(*curr)->next;
    }
    pthread_mutex_unlock(&texture_mutex);
    return false;
}

static bool on_yuv(const int64_t key, const uint8_t *data, const size_t length, const int width, const int height) {
    pthread_mutex_lock(&texture_mutex);
    texture_data_t *tex = find_texture(key);
    if (tex != NULL) {
        tex->width = width;
        tex->height = height;
        if (tex->buffer_size < length) {
            tex->buffer = (uint8_t *) realloc(tex->buffer, length);
            tex->buffer_size = length;
        }
        if (tex->buffer != NULL && data != NULL) {
            memcpy(tex->buffer, data, length);
            tex->is_dirty = true;
        }
        pthread_mutex_unlock(&texture_mutex);
        return true;
    }
    pthread_mutex_unlock(&texture_mutex);
    return false;
}

static void init_gl_texture(GLuint *tex_id) {
    glGenTextures(1, tex_id);
    glBindTexture(GL_TEXTURE_2D, *tex_id);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
}

static bool render_yuv_to_rgb(texture_data_t *tex) {
    if (!ensure_yuv_program())
        return false;

    if (tex->y_texture_id == 0)
        init_gl_texture(&tex->y_texture_id);
    if (tex->uv_texture_id == 0)
        init_gl_texture(&tex->uv_texture_id);
    if (tex->rgb_texture_id == 0)
        init_gl_texture(&tex->rgb_texture_id);

    if (tex->fbo == 0) {
        glGenFramebuffers(1, &tex->fbo);
    }

    int w = tex->width;
    int h = tex->height;
    const uint8_t *y_data = tex->buffer;
    const uint8_t *uv_data = tex->buffer + w * h;

    glBindTexture(GL_TEXTURE_2D, tex->y_texture_id);
    if (!tex->allocated || tex->allocated_width != w || tex->allocated_height != h) {
        glTexImage2D(GL_TEXTURE_2D, 0, GL_LUMINANCE, w, h, 0, GL_LUMINANCE, GL_UNSIGNED_BYTE, y_data);
    } else {
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_LUMINANCE, GL_UNSIGNED_BYTE, y_data);
    }

    glBindTexture(GL_TEXTURE_2D, tex->uv_texture_id);
    if (!tex->allocated || tex->allocated_width != w || tex->allocated_height != h) {
        glTexImage2D(GL_TEXTURE_2D, 0, GL_LUMINANCE_ALPHA, w / 2, h / 2, 0, GL_LUMINANCE_ALPHA, GL_UNSIGNED_BYTE, uv_data);
    } else {
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w / 2, h / 2, GL_LUMINANCE_ALPHA, GL_UNSIGNED_BYTE, uv_data);
    }

    glBindTexture(GL_TEXTURE_2D, tex->rgb_texture_id);
    if (!tex->allocated || tex->allocated_width != w || tex->allocated_height != h) {
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
        tex->allocated = true;
        tex->allocated_width = w;
        tex->allocated_height = h;
    }

    GLint prev_fbo = 0;
    glGetIntegerv(GL_FRAMEBUFFER_BINDING, &prev_fbo);
    GLint prev_viewport[4];
    glGetIntegerv(GL_VIEWPORT, prev_viewport);

    glBindFramebuffer(GL_FRAMEBUFFER, tex->fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex->rgb_texture_id, 0);

    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
        fprintf(stderr, "[texture_rgba_renderer] FBO incomplete\n");
        glBindFramebuffer(GL_FRAMEBUFFER, prev_fbo);
        glViewport(prev_viewport[0], prev_viewport[1], prev_viewport[2], prev_viewport[3]);
        return false;
    }

    glViewport(0, 0, w, h);
    glUseProgram(yuv_program);

    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, tex->y_texture_id);
    glUniform1i(yuv_uniform_y_tex, 0);

    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, tex->uv_texture_id);
    glUniform1i(yuv_uniform_uv_tex, 1);

    static const GLfloat vertices[] = {
        -1.0f, -1.0f, 0.0f, 0.0f,
         1.0f, -1.0f, 1.0f, 0.0f,
        -1.0f,  1.0f, 0.0f, 1.0f,
         1.0f,  1.0f, 1.0f, 1.0f,
    };

    glVertexAttribPointer(yuv_attr_position, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(GLfloat), vertices);
    glEnableVertexAttribArray(yuv_attr_position);
    glVertexAttribPointer(yuv_attr_texcoord, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(GLfloat), vertices + 2);
    glEnableVertexAttribArray(yuv_attr_texcoord);

    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);

    glDisableVertexAttribArray(yuv_attr_position);
    glDisableVertexAttribArray(yuv_attr_texcoord);

    glBindFramebuffer(GL_FRAMEBUFFER, prev_fbo);
    glViewport(prev_viewport[0], prev_viewport[1], prev_viewport[2], prev_viewport[3]);
    glUseProgram(0);
    glActiveTexture(GL_TEXTURE0);

    return true;
}

bool rgba_renderer_texture_callback(
    const void *user_data,
    int64_t texture_id,
    size_t width,
    size_t height,
    FlutterOpenGLTexture *texture_out
) {
    (void) user_data;
    (void) width;
    (void) height;

    pthread_mutex_lock(&texture_mutex);

    if (abandoned_texture_count > 0) {
        glDeleteTextures(abandoned_texture_count, abandoned_texture_ids);
        abandoned_texture_count = 0;
    }
    if (abandoned_fbo_count > 0) {
        glDeleteFramebuffers(abandoned_fbo_count, abandoned_fbo_ids);
        abandoned_fbo_count = 0;
    }

    texture_data_t *tex = find_texture(texture_id);

    if (tex == NULL || tex->width <= 0 || tex->height <= 0 || tex->buffer == NULL) {
        pthread_mutex_unlock(&texture_mutex);
        return false;
    }

    if (tex->is_dirty) {
        if (!render_yuv_to_rgb(tex)) {
            pthread_mutex_unlock(&texture_mutex);
            return false;
        }
        tex->is_dirty = false;
    }

    if (tex->rgb_texture_id == 0) {
        pthread_mutex_unlock(&texture_mutex);
        return false;
    }

    texture_out->target = GL_TEXTURE_2D;
    texture_out->name = tex->rgb_texture_id;
    texture_out->format = GL_RGBA8_OES;

    pthread_mutex_unlock(&texture_mutex);
    return true;
}

#ifdef __cplusplus
extern "C" {
#endif

__attribute__((visibility("default"))) __attribute__((used)) int64_t
FlutterRgbaRendererPluginCreateTexture(int64_t key) {
    const int64_t tex_id = create_texture(key);
    if (global_engine && g_procs) {
        g_procs->RegisterExternalTexture(global_engine, tex_id);
    }
    return tex_id;
}

__attribute__((visibility("default"))) __attribute__((used)) void
FlutterRgbaRendererPluginCloseTexture(int64_t key) {
    if (global_engine && g_procs) {
        g_procs->UnregisterExternalTexture(global_engine, key);
    }
    close_texture(key);
}

__attribute__((visibility("default"))) __attribute__((used)) void
FlutterRgbaRendererPluginOnYuv(void *texture_rgba_ptr, const uint8_t *buffer, int len, int width, int height) {
    const int64_t key = (intptr_t) texture_rgba_ptr;

    const bool result = on_yuv(key, buffer, (size_t) len, width, height);
    if (result && global_engine && g_procs) {
        g_procs->MarkExternalTextureFrameAvailable(global_engine, key);
    }
}

#ifdef __cplusplus
}
#endif

static int on_method_call(char *channel, struct platch_obj *object, FlutterPlatformMessageResponseHandle *responsehandle) {
    (void) channel;

    const char *method_name = object->method;
    struct std_value *args = &object->std_arg;

    if (strcmp(method_name, "createTexture") == 0) {
        struct std_value *key_val = stdmap_get_str(args, (char *) "key");
        int64_t key = 0;
        if (key_val)
            key = AS_HACK(key_val)->type == 3 ? AS_HACK(key_val)->int32_value : AS_HACK(key_val)->int64_value;

        const int64_t tex_id = create_texture(key);

        if (global_engine && g_procs) {
            g_procs->RegisterExternalTexture(global_engine, tex_id);
        }

        uint8_t payload[10] = { 0x00, 0x04 };
        memcpy(payload + 2, &tex_id, 8);

        if (global_engine && g_procs) {
            g_procs->SendPlatformMessageResponse(global_engine, responsehandle, payload, 10);
        }
        return 0;
    }
    if (strcmp(method_name, "closeTexture") == 0) {
        struct std_value *key_val = stdmap_get_str(args, (char *) "key");
        int64_t key = 0;
        if (key_val)
            key = (AS_HACK(key_val)->type == 3) ? AS_HACK(key_val)->int32_value : AS_HACK(key_val)->int64_value;

        if (global_engine && g_procs) {
            g_procs->UnregisterExternalTexture(global_engine, key);
        }
        const bool result = close_texture(key);

        const uint8_t payload[2] = { 0x00, result ? 0x01 : 0x02 };
        if (global_engine && g_procs) {
            g_procs->SendPlatformMessageResponse(global_engine, responsehandle, payload, 2);
        }
        return 0;
    }
    if (strcmp(method_name, "getTexturePtr") == 0) {
        struct std_value *key_val = stdmap_get_str(args, (char *) "key");
        int64_t key = 0;
        if (key_val)
            key = AS_HACK(key_val)->type == 3 ? AS_HACK(key_val)->int32_value : AS_HACK(key_val)->int64_value;

        uint8_t payload[10] = { 0x00, 0x04 };
        memcpy(payload + 2, &key, 8);

        if (global_engine && g_procs) {
            g_procs->SendPlatformMessageResponse(global_engine, responsehandle, payload, 10);
        }
        return 0;
    }

    if (global_engine && g_procs) {
        g_procs->SendPlatformMessageResponse(global_engine, responsehandle, NULL, 0);
    }
    return 0;
}

int texture_rgba_renderer_plugin_init(const FlutterEngine engine, FlutterEngineProcTable *procs) {
    global_engine = engine;
    g_procs = procs;

    plugin_registry_set_receiver_locked("texture_rgba_renderer", kStandardMethodCall, on_method_call);

    return 0;
}
