from copy import copy
def getMedianUnmanaged(a):
   if not a:
       return None
   newl = copy(a)
   newl.sort()
   while True:
       try:
           newl.remove(0)
       except ValueError:
           if newl:
               return newl[len(newl)/2]
           return 0

# def getMedianUnmanaged(a):
#     lst = sorted(a)
#     if len(lst) < 1:
#         return None
#     while True:
#         try:
#             newl.remove(0)
#         except:
#             if len(lst) %2 == 1:
#                 return lst[((len(lst)+1)/2)-1]
#             else:
#                 return float(sum(lst[(len(lst)/2)-1:(len(lst)/2)+1]))/2.0

def getMedian(a):
    median = getMedianUnmanaged(a)
    return median

