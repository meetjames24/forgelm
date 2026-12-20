/** @type {import('next').NextConfig} */
const apiPort = process.env.LAB_API_PORT || "8333";

const nextConfig = {
  reactStrictMode: true,
  async rewrites() {
    return [
      {
        source: "/api/:path*",
        destination: `http://127.0.0.1:${apiPort}/api/:path*`,
      },
      {
        source: "/v1/:path*",
        destination: `http://127.0.0.1:${apiPort}/v1/:path*`,
      },
    ];
  },
};

export default nextConfig;
