// dlib's face detector, 68-point landmarks and aligned face crop, for the browser.
// Each call mirrors what the Python bindings do for src/bmi/pipeline.py.
#include <dlib/image_processing.h>
#include <dlib/image_processing/frontal_face_detector.h>
#include <dlib/image_transforms.h>

#include <cstdint>
#include <istream>
#include <streambuf>
#include <vector>

namespace {

dlib::frontal_face_detector detector;
dlib::shape_predictor predictor;

// Reads a model where it already is: a second copy of 96 MB is a lot on a phone.
struct View : std::streambuf {
    View(char* data, int length) { setg(data, data, data + length); }
};

dlib::array2d<dlib::rgb_pixel> from_rgb(const std::uint8_t* rgb, int width, int height) {
    dlib::array2d<dlib::rgb_pixel> image(height, width);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x, rgb += 3) image[y][x] = dlib::rgb_pixel(rgb[0], rgb[1], rgb[2]);
    return image;
}

}  // namespace

extern "C" {

void load(char* model, int length) {
    detector = dlib::get_frontal_face_detector();
    View view(model, length);
    std::istream stream(&view);
    dlib::deserialize(predictor, stream);
}

// Writes left, top, right, bottom of the largest face, after enlarging once. Returns faces found.
int detect(const std::uint8_t* rgb, int width, int height, int* out) {
    auto image = from_rgb(rgb, width, height);
    dlib::pyramid_down<2> pyramid;
    dlib::array2d<dlib::rgb_pixel> enlarged;
    dlib::pyramid_up(image, enlarged, pyramid);
    const std::vector<dlib::rectangle> found = detector(enlarged);
    unsigned long best = 0;
    for (const auto& larger : found) {
        const dlib::rectangle rect = pyramid.rect_down(larger, 1);
        if (rect.area() > best) {
            best = rect.area();
            out[0] = rect.left();
            out[1] = rect.top();
            out[2] = rect.right();
            out[3] = rect.bottom();
        }
    }
    return found.size();
}

// Writes the 68 (x, y) landmarks of the face in `rect`.
void landmarks(const std::uint8_t* rgb, int width, int height, const int* rect, int* out) {
    auto image = from_rgb(rgb, width, height);
    const auto shape = predictor(image, dlib::rectangle(rect[0], rect[1], rect[2], rect[3]));
    for (unsigned long i = 0; i < shape.num_parts(); ++i) {
        out[2 * i] = shape.part(i).x();
        out[2 * i + 1] = shape.part(i).y();
    }
}

// Writes the aligned `size` x `size` face, as dlib.get_face_chip does.
void chip(const std::uint8_t* rgb, int width, int height, const int* rect, int size, double padding,
          std::uint8_t* out) {
    auto image = from_rgb(rgb, width, height);
    const auto shape = predictor(image, dlib::rectangle(rect[0], rect[1], rect[2], rect[3]));
    dlib::array2d<dlib::rgb_pixel> face;
    dlib::extract_image_chip(image, dlib::get_face_chip_details(shape, size, padding), face);
    for (long y = 0; y < face.nr(); ++y)
        for (long x = 0; x < face.nc(); ++x) {
            *out++ = face[y][x].red;
            *out++ = face[y][x].green;
            *out++ = face[y][x].blue;
        }
}
}
