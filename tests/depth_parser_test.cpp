// Feed DepthPacketStreamParser one well-formed subpacket whose footer claims subsequence N.
#include <libfreenect2/depth_packet_stream_parser.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
int main(int argc, char **argv)
{
  unsigned sub = argc > 1 ? (unsigned)strtoul(argv[1], 0, 10) : 10;
  const size_t single_image = 512*424*11/8;
  std::vector<unsigned char> data(single_image + sizeof(libfreenect2::DepthSubPacketFooter));
  libfreenect2::DepthSubPacketFooter footer;
  memset(&footer, 0, sizeof(footer));
  footer.length = single_image;
  footer.subsequence = sub;
  memcpy(&data[single_image], &footer, sizeof(footer));
  libfreenect2::DepthPacketStreamParser parser;
  parser.onDataReceived(&data[0], data.size());
  printf("subsequence %u accepted without memory error\n", sub);
  return 0;
}
