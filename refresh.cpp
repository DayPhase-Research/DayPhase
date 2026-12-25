// One-second FIFO queue simulation for ten-minute FaaS forecast refreshes.
#include <array>
#include <cstdlib>
#include <stdexcept>
#ifdef NDEBUG
#error "The replay requires enabled assertions"
#endif
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>
using namespace std;
using I = long long;
constexpr int C = 226, H = 144, D = 10;
vector<int> read_rates(string path, int n) {
  static_assert(sizeof(int) == 4);
  vector<int> a(n);
  ifstream in("inputs/" + path + ".bin", ios::binary);
  if (!in.read((char *)a.data(), n * 4) || in.peek() != EOF)
    throw runtime_error("Rate file length mismatch");
  for (int v : a)
    assert(v >= 0 && v < 100001);
  return a;
}
struct Stat {
  I to = 0, ps = 0, def = 0, starve = 0, capacity = 0;
  array<I, 10> hist{};
  I count() const { return accumulate(hist.begin(), hist.end(), to); }
  I wait() const {
    I t = 0;
    for (int i = 1; i < D; i++)
      t += i * hist[i];
    return t;
  }
  I q() const { return wait() + 9 * to; }
  Stat &operator+=(const Stat &a) {
    to += a.to;
    ps += a.ps;
    def += a.def;
    starve += a.starve;
    capacity += a.capacity;
    for (int i = 0; i < D; i++)
      hist[i] += a.hist[i];
    return *this;
  }
};
struct Queue {
  array<int, D> q{};
  int count = 0;
  // Oldest request served first. A fixed queue state makes the next identical
  // second exact.
  Stat run(int a, int pods, int seconds, bool drain = false) {
    Stat r;
    int rate = 5 * pods;
    if (!drain) {
      r.ps = I(pods) * seconds;
      r.def = I(max(0, a - rate)) * seconds;
      r.starve = (a > rate) * seconds;
      r.capacity = I(rate) * seconds;
    }
    if (!count && a <= rate) {
      r.hist[0] = I(a) * seconds;
      return r;
    }
    while (seconds) {
      q[0] = a;
      auto old = q;
      int left = rate;
      array<int, D> out{};
      for (int i = D - 1; i >= 0; --i) {
        int served = min(left, q[i]);
        left -= served;
        q[i] -= served;
        out[i] = served;
      }
      int timed = q[9];
      count += a - (rate - left) - timed;
      for (int i = 9; i >= 1; --i)
        q[i] = q[i - 1];
      int mult = (q == old) ? seconds : 1;
      for (int i = 0; i < D; i++)
        r.hist[i] += I(mult) * out[i];
      r.to += I(mult) * timed;
      seconds -= mult;
    }
    return r;
  }
};
int pods(int v, int t) { return clamp((v * 2 + t - 1) / t, 1, 64); }

#include <queue>
struct Choice {
  int forecast, k, lane;
  bool operator<(const Choice &rhs) const {
    // Compare predicted rates per pod, breaking ties by smaller channel index.
    int delta = forecast * rhs.k - rhs.forecast * k;
    return delta ? delta < 0 : lane > rhs.lane;
  }
};

int main(int argc, char **argv) {
  assert(argc == 3);
  int slots = atoi(argv[1]), first = atoi(argv[2]);
  assert((slots == 231 && first == 1613) || (slots == 461 && first == 1844));
  auto demand = read_rates("demand", (slots + 1) * C);
  auto pred = read_rates("refresh", slots * C);
  vector<int> native(slots * C), same(slots * C, 1);
  for (int j = 0; j < slots; j++) {
    // The total is recomputed from the preceding demand at each refresh.
    int budget = 0;
    priority_queue<Choice> heap;
    for (int c = 0; c < C; c++) {
      int k = j * C + c;
      native[k] = pods(pred[k], 7);
      budget += pods(demand[k], 7);
      heap.push({pred[k], 1, c});
    }
    for (int t = C; t < budget; t++) {
      auto u = heap.top();
      heap.pop();
      same[j * C + u.lane]++;
      u.k++;
      if (u.k < 64)
        heap.push(u);
    }
    assert(accumulate(same.begin() + j * C, same.begin() + (j + 1) * C, 0) ==
           budget);
  }
  cout << "origin,policy,requests,excess_seconds,timeouts,pod_seconds,served_"
          "wait,deficit,overload\n";
  for (int o = 0; o <= slots - H; o++) {
    for (int b = 0; b < 2; b++) {
      auto &v = b ? same : native;
      Stat agg;
      for (int c = 0; c < C; c++) {
        Queue q;
        int old = pods(demand[o * C + c], 7);
        for (int j = 0; j < H; j++) {
          int k = (o + j) * C + c;
          int a = demand[k + C], fresh = v[k];
          // Equal budgets take effect after five minutes. Native scale-up takes
          // one.
          if (b)
            agg += q.run(a, old, 300);
          else {
            agg += q.run(a, old, 60);
            agg += q.run(a, max(old, fresh), 240);
          }
          agg += q.run(a, fresh, 300);
          old = fresh;
        }
        agg += q.run(0, old, 9, true);
        assert(!q.count);
      }
      I n = 600LL * accumulate(demand.begin() + (o + 1) * C,
                               demand.begin() + (o + 1 + H) * C, 0LL);
      assert(agg.count() == n);
      cout << first + o << ',' << (b ? "refresh_delay" : "refresh") << ',' << n
           << ',' << agg.q() << ',' << agg.to << ',' << agg.ps << ','
           << agg.wait() << ',' << agg.def << ',' << agg.starve << "\n";
    }
  }
  return 0;
}
